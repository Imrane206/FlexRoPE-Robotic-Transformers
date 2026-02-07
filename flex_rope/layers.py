import torch
import torch.nn as nn

class FlexRoPE_Complex(nn.Module):
    def __init__(self, dim, n_heads, base=10000.0):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        
        # 1. حل مشكلة الاستقرار (The Log-Space Fix)
        # بدلاً من تعلم theta مباشرة (التي قد تصبح سالبة أو صفر)، نتعلم log(theta).
        # المعادلة: theta = exp(learned_parameter)
        # هذا يضمن أن التردد دائماً موجب ومستقر.
        
        # حساب الترددات الأولية
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        
        # نأخذ اللوغاريتم لنجعله هو البارامتر القابل للتعلم
        # nn.Parameter يضمن أن الـ Optimizer يراه ويحدثه
        self.log_theta = nn.Parameter(torch.log(inv_freq).repeat(n_heads, 1))

    def forward(self, x):
        """
        x shape: [Batch, Heads, Seq_Len, Dim]
        """
        batch, heads, seq_len, dim = x.shape
        
        # 2. استرجاع الترددات الحقيقية (Stable Exponentiation)
        # theta الآن مضمونة رياضياً أن تكون موجبة
        freqs = torch.exp(self.log_theta) # [Heads, Dim/2]
        
        # إنشاء مصفوفة المواقع (Positions)
        t = torch.arange(seq_len, device=x.device, dtype=freqs.dtype)
        
        # حساب الزوايا لكل رأس (Head-Specific Angles)
        # Outer Product: [Seq_Len, 1] * [Heads, Dim/2] -> [Heads, Seq_Len, Dim/2]
        freqs_cis = torch.einsum('i,jk->jik', t, freqs)
        
        # 3. حل مشكلة السرعة (The Complex Space Optimization)
        # بدلاً من ضربات المصفوفات التقليدية، نحول البيانات لأعداد مركبة
        # PyTorch يدعم Complex Tensors وهذا أسرع بكثير في الحساب
        
        # تحويل الزوايا إلى أعداد مركبة قطبية: exp(i * theta) = cos + i*sin
        # هذه خطوة واحدة تحسب الـ sin والـ cos معاً
        rope_complex = torch.polar(torch.ones_like(freqs_cis), freqs_cis)
        
        # تحويل المدخلات x إلى أعداد مركبة
        # نأخذ كل رقمين متجاورين ونعتبرهما (Real, Imaginary)
        x_complex = torch.view_as_complex(x.float().reshape(batch, heads, seq_len, -1, 2))
        
        # 4. عملية الدوران (The Fast Rotation)
        # ضرب الأعداد المركبة: عملية واحدة بدلاً من 4 عمليات (كما في الكود القديم)
        # x_rotated = x * e^(i*theta)
        x_out_complex = x_complex * rope_complex.unsqueeze(0) # Broadcasting Batch
        
        # إعادة البيانات للشكل الحقيقي (Flatten back to real numbers)
        x_out = torch.view_as_real(x_out_complex).flatten(3)
        
        return x_out.type_as(x)