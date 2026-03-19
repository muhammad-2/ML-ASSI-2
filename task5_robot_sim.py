# ═══════════════════════════════════════════════════════════════════════════════
# TASK 5: Robot Command Simulation
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("TASK 5: Robot Command Simulation")
print("=" * 60)
 
# EEG class → robot command mapping
ROBOT_COMMANDS = {
    0: ('Left Hand',  'TURN LEFT',     '←'),
    1: ('Right Hand', 'TURN RIGHT',    '→'),
    2: ('Feet',       'MOVE FORWARD',  '↑'),
    3: ('Rest',       'STOP',          '■'),
}
 
def get_robot_command(predicted_class):
    return ROBOT_COMMANDS.get(predicted_class, ('Unknown', 'STOP', '?'))
 
# Simulate robot using Transformer predictions
lstm_model.eval()
sim_preds, sim_labels = [], []
with torch.no_grad():
    for xb, yb in val_loader:
        xb = xb.to(device)
        preds = lstm_model(xb).argmax(1).cpu().numpy()
        sim_preds.extend(preds)
        sim_labels.extend(yb.numpy())
 
# Show first 20 commands
print("\nRobot Command Sequence (first 20 epochs):")
print(f"{'Step':>4} | {'True Class':12} | {'Predicted':12} | {'Command':14} | {'Status'}")
print("-" * 65)
correct = 0
for i, (true, pred) in enumerate(zip(sim_labels[:20], sim_preds[:20])):
    _, true_cmd,  true_icon  = get_robot_command(true)
    _, pred_cmd,  pred_icon  = get_robot_command(pred)
    status  = "✓ OK" if true == pred else "✗ MISMATCH"
    correct += (true == pred)
    print(f"{i+1:>4} | {true_cmd:12} | {pred_cmd:12} | {pred_icon} {pred_cmd:12} | {status}")
 
print(f"\nSimulation accuracy (20 steps): {correct}/20 = {correct/20:.1%}")
 
# Visualise robot path
fig, ax = plt.subplots(figsize=(10, 5))
pos = [0, 0]   # (x, y)
trajectory = [(0, 0)]
 
for cmd in sim_preds[:30]:
    _, command, _ = get_robot_command(cmd)
    if command == 'MOVE FORWARD':
        pos[1] += 1
    elif command == 'TURN LEFT':
        pos[0] -= 1
    elif command == 'TURN RIGHT':
        pos[0] += 1
    # STOP: no movement
    trajectory.append(tuple(pos))
 
xs, ys = zip(*trajectory)
ax.plot(xs, ys, 'b-o', markersize=5, linewidth=1.5, alpha=0.7)
ax.plot(xs[0],  ys[0],  'gs', markersize=12, label='Start')
ax.plot(xs[-1], ys[-1], 'r*', markersize=15, label='End')
ax.set_title('Simulated Robot Trajectory (30 steps)')
ax.set_xlabel('X position'); ax.set_ylabel('Y position')
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('task5_robot_trajectory.png', dpi=150)
plt.show()
print("Plot saved: task5_robot_trajectory.png")
 