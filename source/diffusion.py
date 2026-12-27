"""TA-Rec diffusion definitions."""
import math
import numpy as np
import torch
import torch.nn.functional as F


def extract(a, t, x_shape):
    batch_size = t.shape[0]
    out = a.gather(-1, t.cpu())
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)


def linear_beta_schedule(timesteps, beta_start, beta_end):
    beta_start = beta_start
    beta_end = beta_end
    return torch.linspace(beta_start, beta_end, timesteps)


def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)


def exp_beta_schedule(timesteps, beta_min=0.1, beta_max=10):
    x = torch.linspace(1, 2 * timesteps + 1, timesteps)
    betas = 1 - torch.exp(- beta_min / timesteps - x * 0.5 * (beta_max - beta_min) / (timesteps * timesteps))
    return betas


def betas_for_alpha_bar(num_diffusion_timesteps, alpha_bar, max_beta=0.999):
    """
    Create a beta schedule that discretizes the given alpha_t_bar function,
    which defines the cumulative product of (1-beta) over time from t = [0,1].
    :param num_diffusion_timesteps: the number of betas to produce.
    :param alpha_bar: a lambda that takes an argument t from 0 to 1 and
                      produces the cumulative product of (1-beta) up to that
                      part of the diffusion process.
    :param max_beta: the maximum beta to use; use values lower than 1 to
                     prevent singularities.
    """
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas)


class diffusion():
    def __init__(self, timesteps, beta_start, beta_end, w, linespace, eta=0.0, sampling_steps=None, beta_sche='linear'):
        self.timesteps = timesteps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.w = w
        self.linespace = linespace


        if beta_sche == 'linear':
            self.betas = linear_beta_schedule(timesteps=self.timesteps, beta_start=self.beta_start, beta_end=self.beta_end)
        elif beta_sche == 'exp':
            self.betas = exp_beta_schedule(timesteps=self.timesteps)
        elif beta_sche =='cosine':
            self.betas = cosine_beta_schedule(timesteps=self.timesteps)
        elif beta_sche =='sqrt':
            self.betas = torch.tensor(betas_for_alpha_bar(self.timesteps, lambda t: 1-np.sqrt(t + 0.0001),)).float()

        # define alphas 
        self.alphas = 1. - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, axis=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - self.alphas_cumprod)

        self.sqrt_recip_alphas_cumprod = torch.sqrt(1. / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1. / self.alphas_cumprod - 1)

        # DDIM uses the same zero-based time for the model and alpha table.
        # eta=0: deterministic transitions given the initial noise.
        # eta=1: the conventional stochastic DDIM variance.
        if not 0.0 <= float(eta) <= 1.0:
            raise ValueError("eta must be in [0, 1]")
        if self.timesteps < 1 or self.linespace < 1:
            raise ValueError("timesteps and linespace must be positive")
        self.ddim_eta = float(eta)
        steps = math.ceil(self.timesteps / self.linespace) if sampling_steps is None else sampling_steps
        if int(steps) != steps or not 1 <= int(steps) <= self.timesteps:
            raise ValueError("sampling_steps must be an integer in [1, timesteps]")
        steps = int(steps)
        self.ddim_timesteps = ([self.timesteps - 1] if steps == 1 else
                              torch.linspace(0, self.timesteps - 1, steps,
                                             dtype=torch.float64).round().long().tolist())
        self.sub_timesteps = len(self.ddim_timesteps)

        # x_{t-1} = self.posterior_mean_coef1 * x_0 + self.posterior_mean_coef2 * x_t + self.posterior_variance * \epsilon
        self.posterior_mean_coef1 = self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)
        self.posterior_mean_coef2 = (1. - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (1. - self.alphas_cumprod)

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = self.betas * (1. - self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)
    
    def q_sample(self, x_start, t, noise=None):
        # print(self.betas)
        if noise is None:
            noise = torch.randn_like(x_start)
            # noise = torch.randn_like(x_start) / 100
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_start.shape
        )
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def p_losses(self, denoise_model, x_start, h, t, noise=None, loss_type="l2"):
        # 
        if noise is None:
            noise = torch.randn_like(x_start) 
            # noise = torch.randn_like(x_start) / 100
        
        # 
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)


        predicted_x = denoise_model(x_noisy, h, t)

        
        # 
        if loss_type == 'l1':
            loss = F.l1_loss(x_start, predicted_x)
        elif loss_type == 'l2':
            loss = F.mse_loss(x_start, predicted_x)
        elif loss_type == "huber":
            loss = F.smooth_l1_loss(x_start, predicted_x)
        else:
            raise NotImplementedError()

        return loss, predicted_x

    def predict_noise_from_start(self, x_t, t, x0):
        return (
            (extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - x0) / \
            extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)
        )
    
    @torch.no_grad()
    def p_sample(self, model_forward, model_forward_uncon, x, h, t, t_index):
        actual_t = self.ddim_timesteps[t_index]
        previous_t = self.ddim_timesteps[t_index - 1] if t_index > 0 else -1
        # Keep the original x0-prediction interface and classifier-free guidance.
        x_start = (1 + self.w) * model_forward(x, h, t) - self.w * model_forward_uncon(x, t)
        # previous_t=-1 is the clean endpoint, alpha_bar=1, not table index 0.
        if previous_t < 0:
            return x_start
        alpha_t = self.alphas_cumprod[actual_t].to(device=x.device, dtype=x.dtype)
        alpha_previous = self.alphas_cumprod[previous_t].to(device=x.device, dtype=x.dtype)
        predicted_noise = (x - alpha_t.sqrt() * x_start) / (1 - alpha_t).sqrt()
        sigma_squared = self.ddim_eta ** 2 * (1 - alpha_previous) / (1 - alpha_t) * (1 - alpha_t / alpha_previous)
        sigma_squared = sigma_squared.clamp_min(0)
        direction = (1 - alpha_previous - sigma_squared).clamp_min(0).sqrt() * predicted_noise
        result = alpha_previous.sqrt() * x_start + direction
        if self.ddim_eta > 0:
            result = result + sigma_squared.sqrt() * torch.randn_like(x)
        return result

    @torch.no_grad()
    def sample(self, model_forward, model_forward_uncon, h):
        x = torch.randn_like(h)
        for index in reversed(range(self.sub_timesteps)):
            step = torch.full((h.shape[0],), self.ddim_timesteps[index],
                              device=h.device, dtype=torch.long)
            x = self.p_sample(model_forward, model_forward_uncon, x, h, step, index)
        return x
