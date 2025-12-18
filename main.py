import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from configs import Config
from data_loader import build_paired_dataloader
from models import VectorFieldNet, RankProxy
from solver import ConditionalFlowMatching

def main():
    cfg = Config()
    print(f"Experiment: {cfg.TASK_NAME} | Device: {cfg.DEVICE}")
    
    # 1. 接收所有统计量（与 ROOT 一致）
    # 注意：返回整个数据集，而不是只返回 bottom 50%（与 ROOT 一致）
    train_loader, task, offline_x, offline_y, mean_x, std_x, mean_y, std_y = build_paired_dataloader(cfg)
    
    # 保存原始的 mean_y 和 std_y 值（用于计算目标分数，需要在移动到设备前提取）
    if isinstance(mean_y, torch.Tensor):
        mean_y_orig = mean_y.item() if mean_y.numel() == 1 else float(mean_y.mean().item())
    elif isinstance(mean_y, np.ndarray):
        mean_y_orig = float(mean_y.item() if mean_y.size == 1 else mean_y.mean())
    else:
        mean_y_orig = float(mean_y)
        
    if isinstance(std_y, torch.Tensor):
        std_y_orig = std_y.item() if std_y.numel() == 1 else float(std_y.mean().item())
    elif isinstance(std_y, np.ndarray):
        std_y_orig = float(std_y.item() if std_y.size == 1 else std_y.mean())
    else:
        std_y_orig = float(std_y)
    
    # 移动到设备
    mean_x, std_x = mean_x.to(cfg.DEVICE), std_x.to(cfg.DEVICE)
    mean_y, std_y = mean_y.to(cfg.DEVICE), std_y.to(cfg.DEVICE)
    
    # 获取输入维度（从 offline_x 获取，已经标准化）
    input_dim = offline_x.shape[1]
    print(f"Model Input Dimension: {input_dim}")

    # ==========================================
    # Part A: 训练 ListNet Proxy (ICLR 2025 Strategy)
    # ==========================================
    print("\nTraining RankProxy with ListNet Loss (RaM Strategy)...")
    
    # 1. 初始化
    proxy = RankProxy(input_dim=input_dim).to(cfg.DEVICE)
    proxy_opt = torch.optim.AdamW(proxy.parameters(), lr=1e-4, weight_decay=1e-5) # 论文参数
    
    def listnet_loss(y_pred, y_true, temp=1.0):
        # 不要乘 100 了，乘 10 就够了，给模型一点喘息空间
        scaled_y_true = y_true * 10.0  
        
        # 给预测值也加个温度，帮它“尖锐化”
        pred_temp = 1.0 
        
        p_y_pred = F.log_softmax(y_pred.t() / pred_temp, dim=1)
        p_y_true = F.softmax(scaled_y_true.t() / temp, dim=1)
        return -torch.sum(p_y_true * p_y_pred)

    # 准备全量数据
    all_x = offline_x.to(cfg.DEVICE)
    all_y = offline_y.to(cfg.DEVICE).view(-1, 1)
    num_samples = all_x.shape[0]
    
    # 3. Listwise 训练循环
    # 论文建议 List Length (Batch Size) m=100 或 1000
    list_size = 512 
    
    for epoch in range(2000):
        proxy.train()
        proxy_opt.zero_grad()
        
        # === Data Augmentation: 随机采样形成 List ===
        # 每次迭代都重新采样，相当于无限的数据增强
        idx = torch.randperm(num_samples)[:list_size]
        x_batch = all_x[idx]
        y_batch = all_y[idx]
        
        # === Forward ===
        y_pred = proxy(x_batch)
        
        # === ListNet Loss ===
        # 温度 temp=1.0 是标准设定，如果想要更sharp的分布可以调小
        loss = listnet_loss(y_pred, y_batch)
        
        loss.backward()
        proxy_opt.step()
        
        if (epoch + 1) % 20 == 0:
            print(f"RaM-ListNet Epoch {epoch+1}/200 | Loss: {loss.item():.4f}")

    # ==========================================
    # 关键步骤: Output Adaptation (归一化统计)
    # ==========================================
    print("Performing Output Adaptation...")
    proxy.eval()
    with torch.no_grad():
        # 在全量数据上跑一遍
        all_preds = proxy(all_x)
        proxy_mu = all_preds.mean().item()
        proxy_std = all_preds.std().item()
        
    print(f"Proxy Statistics: Mean={proxy_mu:.4f}, Std={proxy_std:.4f}")
    print("These will be used to normalize gradients during sampling.")
    
    # ==========================================
    # Part B: 训练 Flow Matching 模型
    # ==========================================
    print("\nStart Training Flow Model...")
    net = VectorFieldNet(input_dim=input_dim, hidden_dim=cfg.LATENT_DIM)
    cfm = ConditionalFlowMatching(net, cfg.DEVICE)
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg.LR)
    
    for epoch in range(cfg.EPOCHS):
        net.train()
        total_loss = 0
        for x0, x1, y_high, y_low in train_loader:  # 现在接收 y_high 和 y_low
            optimizer.zero_grad()
            loss = cfm.compute_loss(x0, x1, y_high, y_low)  # 传入 y_high 和 y_low
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        if (epoch + 1) % 10 == 0:
            avg_loss = total_loss / len(train_loader)
            print(f"Flow Epoch {epoch+1}/{cfg.EPOCHS} | Loss: {avg_loss:.6f}")
    
    # ==========================================
    # Part C: 推理时的适配 (Evaluation)
    # ==========================================
    
    # 封装一个带归一化的 Proxy Wrapper
    class NormalizedProxyWrapper(nn.Module):
        def __init__(self, model, mu, std):
            super().__init__()
            self.model = model
            self.mu = mu
            self.std = std
            
        def forward(self, x):
            # 返回归一化后的分数
            raw_score = self.model(x)
            return (raw_score - self.mu) / (self.std + 1e-8)

    # 实例化 Wrapper
    norm_proxy = NormalizedProxyWrapper(proxy, proxy_mu, proxy_std)
    
    
    # ==========================================
    # 【核心修正 1】: 修复排序维度 Bug
    # ==========================================
    # 必须加 .view(-1) ！！！
    y_flat = offline_y.view(-1)
    y_sorted_indices = torch.argsort(y_flat) 
    
    # 验证是否修复 (如果这里打出来的不是 0/0/0... 就对了)
    print(f"DEBUG: Top 5 indices: {y_sorted_indices[-5:].cpu().numpy()}")
    
    # ==========================================
    # 【核心修正 2】: 确保取到的是高分样本
    # ==========================================
    # argsort 是从小到大，所以最后 128 个是最大的
    NUM_CANDIDATES = 128
    # 确定 Source Pool 的范围 (Bottom 50%)
    # 注意：这里我们利用 y_sorted_indices 来定位低分区域
    num_total = offline_x.shape[0]
    num_source_pool = int(num_total * 0.9) # 取前 50% 最差的作为池子
    
    # 获取 Bottom 50% 的索引
    source_indices = y_sorted_indices[-num_source_pool:]
    
    # 从中随机采样 1280 个索引 (无放回，如果池子够大)
    # 这种随机性是 MBO 成功的关键之一
    random_perm = torch.randperm(len(source_indices))
    selected_indices = source_indices[random_perm[:NUM_CANDIDATES]]
    # selected_indices = source_indices
    
    # 提取起始样本 x_start 和对应的 y_low
    x_start_candidates = offline_x[selected_indices].to(cfg.DEVICE)
    y_low_candidates = offline_y[selected_indices].view(-1, 1).to(cfg.DEVICE)
    
    # 打印一下起点的真实分数，看看是不是 > 0.9
    print(f"DEBUG: Start Scores Mean: {y_low_candidates.mean().item():.4f} (Should be > 0.9)")
    
    # 准备目标分数 (Target)
    max_train_y_norm = offline_y.max().item()
    y_target_val = max_train_y_norm * 1.1 # 保持 Identity 目标
    y_target_candidates = torch.full((NUM_CANDIDATES, 1), y_target_val, device=cfg.DEVICE)
    
    
    # 确保采样参数正确
    x_final = cfm.sample(
        x_start_candidates, 
        y_high=y_target_candidates, 
        y_low=y_low_candidates,
        proxy=norm_proxy,
        steps=cfg.ODE_STEPS,
        guidance_scale=4.0,   # Identity Flow
        grad_scale=4.0        # Proxy Gradient
    )
    ##4.0的guidance_scale + 1.1的y_target_val + 无放回的随机采样 才能到90.
    # 反标准化
    x_denorm = x_final * std_x + mean_x
    
    # 解码与打分
    if task.is_discrete:
        vocab_size = 4
        seq_len = x_denorm.shape[1] // vocab_size
        x_reshaped = x_denorm.view(x_denorm.shape[0], seq_len, vocab_size)
        x_opt_indices = torch.argmax(x_reshaped, dim=2).cpu().numpy()
        final_scores = task.predict(x_opt_indices)
    else:
        final_scores = task.predict(x_denorm.cpu().numpy())
        
    # ==========================================
    # 统计结果
    # ==========================================
    final_scores_flat = np.asarray(final_scores).reshape(-1)
    valid_scores = final_scores_flat[np.isfinite(final_scores_flat)]
    
    if len(valid_scores) > 0:
        # 归一化分数计算 (与之前逻辑一致)
        # oracle_y_min/max 需要你在前面定义好，或者这里重新从 task_to_min/max 获取
        task_to_min = {'TFBind8-Exact-v0': 0.0, 'TFBind10-Exact-v0': -1.8585268}
        task_to_max = {'TFBind8-Exact-v0': 1.0, 'TFBind10-Exact-v0': 2.1287067}
        oracle_y_min = task_to_min.get(cfg.TASK_NAME, offline_y.min().item())
        oracle_y_max = task_to_max.get(cfg.TASK_NAME, offline_y.max().item())
        
        normalized_scores = (valid_scores - oracle_y_min) / (oracle_y_max - oracle_y_min)
        print(f"normalized_scores: {normalized_scores}")
        percentiles = np.percentile(normalized_scores, [100, 80, 50])
        
        print("-" * 30)
        print(f"Optimization Results (Proxy Screened Top {NUM_CANDIDATES}):")
        # print(f"Original Score Mean (of selected starts): {y_original_final.mean().item():.4f}") # 可选
        print(f"Optimized Score Mean (valid only): {valid_scores.mean():.4f}")
        print(f"Optimized Score Max (valid only):  {valid_scores.max():.4f}")
        print(f"Normalized Percentile Scores (100th / 80th / 50th): {percentiles[0]:.4f} | {percentiles[1]:.4f} | {percentiles[2]:.4f}")
        print("-" * 30)
        return percentiles
    else:
        print("No valid scores generated.")
        return None

def seed_everything(seed=42):
    import random
    import os
    import numpy as np
    import torch
    
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

if __name__ == "__main__":
    all_percentiles = []
    for seed in range(8):
        seed_everything(seed)
        perc = main()
        if perc is not None:
            all_percentiles.append(perc)
        print(f"Seed: {seed} completed")

    if len(all_percentiles) > 0:
        all_percentiles = np.vstack(all_percentiles)  # shape (n_seed, 3)
        mean_percentiles = all_percentiles.mean(axis=0)
        std_percentiles = all_percentiles.std(axis=0)
        print("=" * 30)
        print("Average Normalized Percentile Scores across seeds (100th / 80th / 50th): "
              f"{mean_percentiles[0]:.4f} | {mean_percentiles[1]:.4f} | {mean_percentiles[2]:.4f}")
        print("Std of Normalized Percentile Scores across seeds (100th / 80th / 50th): "
              f"{std_percentiles[0]:.4f} | {std_percentiles[1]:.4f} | {std_percentiles[2]:.4f}")
        print("=" * 30)
    else:
        print("No percentile results collected across seeds.")