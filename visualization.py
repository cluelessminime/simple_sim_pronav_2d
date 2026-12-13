import matplotlib.pyplot as plt
import numpy as np

from matplotlib.animation import FuncAnimation


def animate_trajectory(t, x1, y1, x2, y2):

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.set_xlim(min(min(x1), min(x2)) - 500,
                max(max(x1), max(x2)) + 500)

    ax.set_ylim(min(min(y1), min(y2)) - 500,
                max(max(y1), max(y2)) + 500)

    ax.set_xlabel("Horizontal position [ft]")
    ax.set_ylabel("Vertical position [ft]")
    ax.set_title("Real-Time Trajectories")
    ax.set_aspect("auto")
    ax.grid()

    trail1, = ax.plot([], [], "b-", label="Object 1")
    trail2, = ax.plot([], [], "r-", label="Object 2")

    point1, = ax.plot([], [], "bo", markersize=8)
    point2, = ax.plot([], [], "ro", markersize=8)

    time_text = ax.text(
        0.02, 0.95, "",
        transform=ax.transAxes,
        verticalalignment="top"
    )

    ax.legend(loc="upper right")

    stride = 5
    dt = t[1] - t[0]

    def update(i):

        trail1.set_data(x1[:i+1], y1[:i+1])
        trail2.set_data(x2[:i+1], y2[:i+1])

        point1.set_data([x1[i]], [y1[i]])
        point2.set_data([x2[i]], [y2[i]])

        time_text.set_text(f"Time: {t[i]:.2f} s")

        return trail1, trail2, point1, point2, time_text

    animation = FuncAnimation(
        fig,
        update,
        frames=range(0, len(t), stride),
        interval=dt * stride * 1000,
        blit=True,
        repeat=False
    )

    plt.tight_layout()
    plt.show()

    return animation

def plot_results(t, yout, V_P, V_T):

    # State pointers
    sel_r_Px = 0
    sel_r_Py = 1
    sel_v_Px = 2
    sel_v_Py = 3

    sel_r_Tx = 4
    sel_r_Ty = 5
    sel_v_Tx = 6
    sel_v_Ty = 7

    # Relative positions
    r_TPx = yout[:, sel_r_Tx] - yout[:, sel_r_Px]
    r_TPy = yout[:, sel_r_Ty] - yout[:, sel_r_Py]

    # Relative distance
    r_TP = np.sqrt(r_TPx**2 + r_TPy**2)

    # Minimum-distance point
    miss_index = np.argmin(r_TP)

    print(f"Minimum distance: {r_TP[miss_index]:.3f} ft")
    print(f"Time of minimum distance: {t[miss_index]:.3f} s")

    # --------------------------------------------------
    # Figure 1: 2D trajectories
    # --------------------------------------------------
    plt.figure(1, figsize=(10, 5))

    plt.plot(yout[:, sel_r_Px], yout[:, sel_r_Py], label='Pursuer')
    plt.plot(yout[:, sel_r_Tx], yout[:, sel_r_Ty], '--', label='Target')

    plt.plot(yout[0, sel_r_Px], yout[0, sel_r_Py], 'o', label='Pursuer start')
    plt.plot(yout[0, sel_r_Tx], yout[0, sel_r_Ty], 'o', label='Target start')

    plt.xlabel('Downrange [ft]')
    plt.ylabel('Altitude [ft]')
    plt.title('2D Trajectories')
    plt.axis('equal')
    plt.legend()
    plt.grid()
    plt.tight_layout()

    # --------------------------------------------------
    # Figure 7: relative distance
    # --------------------------------------------------
    plt.figure(7, figsize=(10, 5))

    plt.plot(t, r_TP)
    plt.xlabel('Time [s]')
    plt.ylabel('Relative distance [ft]')
    plt.title('Pursuer-Target Distance')
    plt.grid()
    plt.tight_layout()

    # --------------------------------------------------
    # Figure 8: relative distance (log scale)
    # --------------------------------------------------
    plt.figure(8, figsize=(10, 5))

    plt.semilogy(t, r_TP)
    plt.xlabel('Time [s]')
    plt.ylabel('Relative distance [ft]')
    plt.title('Pursuer-Target Distance (Log Scale)')
    plt.grid()
    plt.tight_layout()

    # --------------------------------------------------
    # Figure 9: relative x/y separation
    # --------------------------------------------------
    plt.figure(9, figsize=(10, 5))

    plt.plot(t, r_TPx, label='Relative X distance')
    plt.plot(t, r_TPy, label='Relative Y distance')

    plt.xlabel('Time [s]')
    plt.ylabel('Relative separation [ft]')
    plt.title('Relative Position Components')
    plt.legend()
    plt.grid()
    plt.tight_layout()

    # --------------------------------------------------
    # Figure 10: zoomed trajectory near closest approach
    # --------------------------------------------------
    plt.figure(10, figsize=(10, 5))

    plt.plot(yout[:, sel_r_Px], yout[:, sel_r_Py], label='Pursuer')
    plt.plot(yout[:, sel_r_Tx], yout[:, sel_r_Ty], '--', label='Target')
    plt.plot(yout[miss_index, sel_r_Px], yout[miss_index, sel_r_Py], 'o', label='Pursuer @ min dist')
    plt.plot(yout[miss_index, sel_r_Tx], yout[miss_index, sel_r_Ty], 'o', label='Target @ min dist')

    x_center = 0.5 * (yout[miss_index, sel_r_Px] + yout[miss_index, sel_r_Tx])
    y_center = 0.5 * (yout[miss_index, sel_r_Py] + yout[miss_index, sel_r_Ty])

    plt.xlim(x_center - 5000, x_center + 5000)
    plt.ylim(y_center - 5000, y_center + 5000)

    plt.xlabel('Downrange [ft]')
    plt.ylabel('Altitude [ft]')
    plt.title('Zoomed Trajectory Near Closest Approach')
    plt.axis('equal')
    plt.legend()
    plt.grid()
    plt.tight_layout()

    plt.show()