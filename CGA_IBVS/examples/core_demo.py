"""Run one line-feature calculation without a simulator or clifford."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from cga_ibvs_sim.core import ga41, features

desired_a = np.array([0.1, 0.2, 1.0])
desired_b = np.array([0.4, 0.25, 1.1])
desired = features.make_desired_cga_line(desired_a, desired_b, focal=800.0)
shift = np.array([0.01, -0.02, 0.01])
a, b = desired_a + shift, desired_b + shift
error, interaction, alignment = features.cga_line_camera_block(a, b, desired)
print("Interpretation-plane coefficients:", ga41.pi_from_cga(a, b))
print("Two-dimensional line error:", error)
print("Interaction matrix shape:", interaction.shape)
print("Interaction matrix:")
print(interaction)
print("Absolute normalized alignment:", alignment)
