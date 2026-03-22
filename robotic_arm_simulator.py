"""
2-DOF Planar Robotic Arm Kinematic Simulator
=============================================
Demonstrates: forward/inverse kinematics, trajectory planning,
workspace analysis, and automated position accuracy validation.

Author: [Your Name]
Date:   2026-03
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

# ── ARM PARAMETERS ──────────────────────────────────────────────
L1 = 0.30  # Link 1 length (m)
L2 = 0.25  # Link 2 length (m)
TOLERANCE = 0.002  # Position accuracy spec: ±2 mm

# ── KINEMATICS ──────────────────────────────────────────────────

def forward_kinematics(theta1, theta2):
    """Compute end-effector (x, y) from joint angles (rad)."""
    x = L1 * np.cos(theta1) + L2 * np.cos(theta1 + theta2)
    y = L1 * np.sin(theta1) + L2 * np.sin(theta1 + theta2)
    return x, y


def inverse_kinematics(x, y, elbow_up=True):
    """Compute joint angles (rad) for a target (x, y). Returns (theta1, theta2)."""
    d = (x**2 + y**2 - L1**2 - L2**2) / (2 * L1 * L2)
    d = np.clip(d, -1, 1)  # numerical safety
    theta2 = np.arctan2(np.sqrt(1 - d**2) if elbow_up else -np.sqrt(1 - d**2), d)
    theta1 = np.arctan2(y, x) - np.arctan2(L2 * np.sin(theta2), L1 + L2 * np.cos(theta2))
    return theta1, theta2


# ── TRAJECTORY: STRAIGHT-LINE PATH ─────────────────────────────

num_pts = 80
t = np.linspace(0, 1, num_pts)

# Straight line from point A to point B in Cartesian space
A = np.array([0.35, 0.20])
B = np.array([0.15, 0.35])
targets = np.column_stack([A + (B - A) * ti for ti in t]).T  # (num_pts, 2) -- but let's be explicit:
targets_x = A[0] + (B[0] - A[0]) * t
targets_y = A[1] + (B[1] - A[1]) * t

# Solve IK for every waypoint, then verify with FK
theta1_arr, theta2_arr = [], []
fk_x, fk_y = [], []
errors = []

for tx, ty in zip(targets_x, targets_y):
    t1, t2 = inverse_kinematics(tx, ty)
    theta1_arr.append(t1)
    theta2_arr.append(t2)
    fx, fy = forward_kinematics(t1, t2)
    fk_x.append(fx)
    fk_y.append(fy)
    errors.append(np.sqrt((fx - tx)**2 + (fy - ty)**2))

errors = np.array(errors)

# ── WORKSPACE BOUNDARY ──────────────────────────────────────────

ws_angles = np.linspace(0, 2 * np.pi, 300)
ws_outer_x = (L1 + L2) * np.cos(ws_angles)
ws_outer_y = (L1 + L2) * np.sin(ws_angles)
ws_inner_x = abs(L1 - L2) * np.cos(ws_angles)
ws_inner_y = abs(L1 - L2) * np.sin(ws_angles)

# ── TEST VALIDATION ─────────────────────────────────────────────

max_err = errors.max()
mean_err = errors.mean()
all_pass = np.all(errors < TOLERANCE)

print("=" * 55)
print("  2-DOF ROBOTIC ARM — KINEMATIC VALIDATION REPORT")
print("=" * 55)
print(f"  Link lengths        : L1 = {L1*1000:.0f} mm, L2 = {L2*1000:.0f} mm")
print(f"  Trajectory           : straight line, {num_pts} waypoints")
print(f"  Start                : ({A[0]*1000:.1f}, {A[1]*1000:.1f}) mm")
print(f"  End                  : ({B[0]*1000:.1f}, {B[1]*1000:.1f}) mm")
print("-" * 55)
print(f"  Max position error   : {max_err*1000:.4f} mm")
print(f"  Mean position error  : {mean_err*1000:.4f} mm")
print(f"  Tolerance spec       : ±{TOLERANCE*1000:.1f} mm")
print(f"  Result               : {'✅ ALL WAYPOINTS PASS' if all_pass else '❌ FAIL — see error plot'}")
print("=" * 55)

# ── VISUALIZATION ───────────────────────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
fig.suptitle("2-DOF Robotic Arm Kinematic Simulator", fontsize=14, fontweight="bold")

# --- Plot 1: Workspace + trajectory + arm snapshots ---
ax = axes[0]
ax.fill(ws_outer_x, ws_outer_y, alpha=0.08, color="blue", label="Workspace (outer)")
ax.plot(ws_outer_x, ws_outer_y, "b--", linewidth=0.7)
if abs(L1 - L2) > 0.001:
    ax.fill(ws_inner_x, ws_inner_y, color="white")
    ax.plot(ws_inner_x, ws_inner_y, "b--", linewidth=0.7)

ax.plot(targets_x, targets_y, "r-", linewidth=2, label="Commanded path")
ax.plot(fk_x, fk_y, "gx", markersize=3, label="FK-verified positions")

# Draw arm at a few poses
for i in np.linspace(0, num_pts - 1, 5, dtype=int):
    elbow_x = L1 * np.cos(theta1_arr[i])
    elbow_y = L1 * np.sin(theta1_arr[i])
    ex, ey = fk_x[i], fk_y[i]
    ax.plot([0, elbow_x, ex], [0, elbow_y, ey], "k-o", linewidth=1.2,
            markersize=4, alpha=0.4)

ax.plot(0, 0, "ks", markersize=8)
ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_title("Workspace & Trajectory")
ax.set_aspect("equal")
ax.legend(fontsize=7, loc="upper left")
ax.grid(True, alpha=0.3)

# --- Plot 2: Joint angles over trajectory ---
ax = axes[1]
ax.plot(t, np.degrees(theta1_arr), "b-", label="θ₁ (shoulder)")
ax.plot(t, np.degrees(theta2_arr), "r-", label="θ₂ (elbow)")
ax.set_xlabel("Trajectory progress (0→1)")
ax.set_ylabel("Joint angle (°)")
ax.set_title("Joint Space Trajectory")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# --- Plot 3: Position error with tolerance band ---
ax = axes[2]
ax.plot(t, errors * 1000, "m-", linewidth=1.5, label="Position error")
ax.axhline(y=TOLERANCE * 1000, color="red", linestyle="--", linewidth=1, label=f"Tolerance (±{TOLERANCE*1000:.1f} mm)")
ax.fill_between(t, 0, TOLERANCE * 1000, alpha=0.1, color="green")
ax.set_xlabel("Trajectory progress (0→1)")
ax.set_ylabel("Error (mm)")
ax.set_title("Position Accuracy Validation")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("robotic_arm_results.png", dpi=150, bbox_inches="tight")
print("\n  Plot saved → robotic_arm_results.png")
plt.show()
