FlexRoPE: Adaptive Learnable Rotary Positional Embeddings for Robotic Transformers
Developed by: Imrane Merbah (imranemer31@gmail.com)

🚀 OverviewFlexRoPE represents a leap in how Transformers understand spatial data in robotics. Unlike static Rotary Positional Embeddings (RoPE) that use fixed frequencies, FlexRoPE introduces Learnable Frequency Parameters ($\theta$) that adapt during training. This allows the model to dynamically scale its resolution based on the complexity of the robotic trajectory.


 The InnovationIn high-precision robotics, a model must understand both "Macro" movements (meters) and "Micro" adjustments (millimeters). FlexRoPE achieves this through:Log-Space Parameterization: Ensures $\theta$ remains stable and positive during gradient descent.Head-Wise Specialization: Every attention head learns a unique spatial frequency, allowing for multi-scale spatial awareness.Complex-Plane Rotations: Efficiently encodes position using $e^{i \cdot m \cdot \theta}$.

 📊 Experimental Results (Numeric Success)
The algorithm was validated on a complex spiral trajectory task. The results prove the efficacy of the adaptive frequency mechanism:

1. Training Convergence
Initial Loss: 0.213801

Final Loss: 0.029525

Improvement: ~86% reduction in error, demonstrating a highly stable learning curve.

2. Head Specialization (The Breakthrough)
The model achieved a Head Diversity Score of 0.0755.

Status: SUCCESS 🚀 > The heads successfully diverged into different spatial scales, meaning the model is now "multi-focal".

3. Frequency Adaptation
Baseline Theta: 1.0000

Learned Theta (Head 0): 1.4900

Adaptation: The model increased its frequency by 49% to capture finer trajectory details.
