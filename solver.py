import torch

class ConditionalFlowMatching:
    def __init__(self, model, device):
        self.model = model.to(device)
        self.device = device
        
    def compute_loss(self, x0, x1, y_high, y_low):
        """
        CFG 训练：随机丢弃 y_high
        """
        x0, x1 = x0.to(self.device), x1.to(self.device)
        y_high = y_high.to(self.device)
        y_low = y_low.to(self.device)
        B = x0.shape[0]
        
        t = torch.rand(B, 1, device=self.device)
        x_t = (1 - t) * x0 + t * x1
        u_t = x1 - x0
        
        # === CFG 训练: 15% 概率生成 Mask ===
        #p_uncond = 0.15 #是经验值
        drop_mask = (torch.rand(B, 1, device=self.device) < 0.15)
        # drop_mask = None
        
        # 传入 Mask
        v_pred = self.model(x_t, t, y_high, y_low, drop_mask=drop_mask)
        
        loss = torch.mean((v_pred - u_t) ** 2)
        return loss

    @torch.no_grad()
    def sample(self, x_start, y_high, y_low, proxy=None, steps=100, guidance_scale=1.0, grad_scale=0.0):
        """
        CFG 采样: v = v_uncond + scale * (v_cond - v_uncond)
        注意：现在的 guidance_scale 含义变了，不再是梯度步长，而是 CFG 强度。
        通常范围在 1.0 (无引导) 到 5.0 (强引导) 之间。
        """
        self.model.eval()
        x_current = x_start.clone().to(self.device)
        B = x_current.shape[0]
        
        # 准备条件
        if isinstance(y_high, float): y_high = torch.full((B, 1), y_high, device=self.device)
        else: y_high = y_high.to(self.device)
            
        if isinstance(y_low, float): y_low = torch.full((B, 1), y_low, device=self.device)
        else: y_low = y_low.to(self.device)

        # 预先创建 unconditional mask (全 True) 和 conditional mask (全 False)
        # 注意：在 eval 模式下，直接控制 mask 即可
        mask_uncond = torch.ones((B, 1), device=self.device, dtype=torch.bool)
        mask_cond = torch.zeros((B, 1), device=self.device, dtype=torch.bool)

        dt = 1.0 / steps
        
        for i in range(steps):
            t_val = i / steps
            t = torch.full((B, 1), t_val, device=self.device)
            
            # === 1. 计算 Proxy 梯度 (外推发动机) ===
            grad_guidance = torch.zeros_like(x_current)
            if proxy is not None and grad_scale > 0:
                with torch.enable_grad():  # 强制开启
                    x_in = x_current.detach().clone() # 先 detach 出来
                    x_in.requires_grad = True         # 再手动开启梯度
                    
                    score = proxy(x_in)
                    
                    # 验证一下 score 是否有 grad_fn，如果没有，说明 proxy 内部断了
                    # print(score.grad_fn) 
                    
                    grad_guidance = torch.autograd.grad(score.sum(), x_in)[0]
                
                # 拿到梯度后，立即 detach，避免显存泄漏
                grad_guidance = grad_guidance.detach()
                
            # 2. 计算 Flow (CFG=1.0)
            # 此时 v_flow ≈ v_cond ≈ 0 (对于精英样本)
            with torch.no_grad():
                v_cond = self.model(x_current, t, y_high, y_low, drop_mask=mask_cond)
                v_uncond = self.model(x_current, t, y_high, y_low, drop_mask=mask_uncond)
                v_flow = v_uncond + guidance_scale * (v_cond - v_uncond)
                # v_flow = v_cond
            
            # 3. 叠加
            # 最终速度 = 0 (Flow) + 梯度 (Proxy)
            v_final = v_flow + grad_scale * grad_guidance
            
            x_current = x_current + v_final * dt
            
        return x_current