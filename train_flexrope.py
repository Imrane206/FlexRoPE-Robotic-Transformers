import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import math

# استيراد الطبقة التي كتبناها سابقاً (تأكد أن الملف في نفس المجلد)
from flex_rope.layers import FlexRoPE_Complex

# ==========================================
# 1. إعداد البيانات الروبوتية (The Physics Simulation)
# ==========================================
def generate_robot_trajectory(batch_size, seq_len, dim):
    """
    توليد بيانات تحاكي حركة ذراع روبوت في مسار لولبي.
    نحتاج لبيانات تتغير فيها "الترددات" المكانية لكي يضطر النموذج للتعلم.
    """
    # الزمن t
    t = torch.linspace(0, 4 * np.pi, seq_len)
    
    data = []
    targets = []
    
    for _ in range(batch_size):
        # إضافة ضجيج عشوائي بسيط لكل عينة (Variability)
        phase_shift = torch.rand(1) * np.pi
        freq_mod = 1.0 + torch.rand(1) * 0.5 # تغيير التردد قليلاً
        
        # المعادلة اللولبية: r = a + b*theta
        # x = r * cos(theta), y = r * sin(theta)
        r = t * 0.5
        x_traj = r * torch.cos(t * freq_mod + phase_shift)
        y_traj = r * torch.sin(t * freq_mod + phase_shift)
        
        # دمج الإحداثيات لتكوين شعاع الدخل [Seq, Dim]
        # نملأ باقي الأبعاد بأصفار أو ضجيج خفيف
        traj = torch.zeros(seq_len, dim)
        traj[:, 0] = x_traj
        traj[:, 1] = y_traj
        
        # الهدف: التنبؤ بالنقطة التالية (Next Token Prediction for Control)
        # Shifted targets
        target_traj = torch.roll(traj, shifts=-1, dims=0)
        # نخفي النقطة الأخيرة لأننا لا نعرف مستقبلها
        target_traj[-1, :] = 0 
        
        data.append(traj)
        targets.append(target_traj)
        
    return torch.stack(data), torch.stack(targets)

# ==========================================
# 2. النموذج الروبوت (The Robot Brain)
# ==========================================
class RobotTransformer(nn.Module):
    def __init__(self, dim, n_heads, depth=2):
        super().__init__()
        self.n_heads = n_heads
        self.dim = dim
        
        # طبقات الإسقاط (Projections)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        
        # طبقتنا "السحرية" (FlexRoPE)
        self.flex_rope = FlexRoPE_Complex(dim // n_heads, n_heads)
        
        # Output Head
        self.out_proj = nn.Linear(dim, dim)
        
    def forward(self, x):
        batch, seq, dim = x.shape
        head_dim = dim // self.n_heads
        
        # 1. تقسيم الرؤوس (Reshape for Multi-Head)
        q = self.q_proj(x).view(batch, seq, self.n_heads, head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq, self.n_heads, head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq, self.n_heads, head_dim).transpose(1, 2)
        
        # 2. تطبيق FlexRoPE (الدوران في الفضاء المعقد)
        # q, k shape: [Batch, Heads, Seq, Head_Dim]
        # الدالة تعيد Tensor حقيقي بعد إجراء العمليات المعقدة داخلياً
        q_rotated = self.flex_rope(q) 
        k_rotated = self.flex_rope(k)
        
        # 3. حساب الانتباه (Scaled Dot-Product Attention)
        # هذا هو "محرك البحث" الذي يقرر أي نقطة سابقة هي الأهم للحركة القادمة
        scores = torch.matmul(q_rotated, k_rotated.transpose(-2, -1)) / math.sqrt(head_dim)
        
        # قناع سببي (Causal Mask) - الروبوت لا يرى المستقبل
        mask = torch.triu(torch.ones(seq, seq), diagonal=1).bool().to(x.device)
        scores.masked_fill_(mask, float('-inf'))
        
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v) # [Batch, Heads, Seq, Head_Dim]
        
        # 4. تجميع الرؤوس (Concatenate)
        out = out.transpose(1, 2).contiguous().view(batch, seq, dim)
        return self.out_proj(out)

# ==========================================
# 3. حلقة التدريب (The Perfect Loop)
# ==========================================

# إعدادات الهايبر-بارامترز
DIM = 64        # حجم الشعاع
HEADS = 4       # عدد الرؤوس (كل رأس سيتعلم مقياساً مختلفاً)
SEQ_LEN = 30    # طول مسار الحركة
BATCH_SIZE = 16
LR = 0.005      # معدل التعلم

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = RobotTransformer(DIM, HEADS).to(device)

# --- الخدعة الاحترافية (Parameter Grouping) ---
# نعطي الترددات (log_theta) حرية أكبر في الحركة
# هذا يفصل "تعلم المكان" عن "تعلم الأوزان"
rope_params = [p for n, p in model.named_parameters() if 'log_theta' in n]
other_params = [p for n, p in model.named_parameters() if 'log_theta' not in n]

optimizer = optim.Adam([
    {'params': other_params, 'lr': LR},
    {'params': rope_params, 'lr': LR * 5.0} # سرعة تعلم أعلى للترددات (5x)
])

loss_fn = nn.MSELoss() # الخسارة الهندسية (المسافة)

print(f"Training on {device}...")
print("Initial Theta (Head 0 - First 3 freqs):\n", torch.exp(model.flex_rope.log_theta[0, :3]).detach().cpu().numpy())

# الحلقة الرئيسية
for epoch in range(100):
    # 1. توليد بيانات جديدة في كل دورة (Infinite Data Stream)
    inputs, targets = generate_robot_trajectory(BATCH_SIZE, SEQ_LEN, DIM)
    inputs, targets = inputs.to(device), targets.to(device)
    
    optimizer.zero_grad()
    
    # 2. التنبؤ
    predictions = model(inputs)
    
    # 3. حساب الخسارة
    loss = loss_fn(predictions, targets)
    
    # 4. التحديث والاشتقاق
    loss.backward()
    
    # منع انفجار الاشتقاق (Gradient Clipping) - مهم جداً في الروبوتات
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    
    optimizer.step()
    
    if epoch % 10 == 0:
        print(f"Epoch {epoch} | Loss: {loss.item():.6f}")

print("\n--- Training Complete ---")
print("Final Theta (Head 0 - First 3 freqs):\n", torch.exp(model.flex_rope.log_theta[0, :3]).detach().cpu().numpy())

# التحليل النهائي: هل تخصصت الرؤوس؟
# نحسب الانحراف المعياري بين الرؤوس لنرى هل اختلفوا عن بعضهم
theta_final = torch.exp(model.flex_rope.log_theta).detach().cpu()
diversity = torch.std(theta_final, dim=0).mean().item()

print(f"\nHead Diversity Score: {diversity:.4f}")
if diversity > 0.01:
    print("SUCCESS: Heads have specialized into different spatial scales! 🚀")
else:
    print("WARNING: Heads are still similar. Try increasing learning rate for theta.")