
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np

def create_animation(history, rows, cols, outdir):
    """
    Creates and saves an animation of the pip movements.
    """
    fig, ax = plt.subplots(figsize=(cols, rows))
    ax.set_xticks(np.arange(-.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-.5, rows, 1), minor=True)
    ax.grid(which='minor', color='black', linestyle='-', linewidth=2)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect('equal', 'box')
    fig.tight_layout()

    # Create a scatter plot for the pips
    pips_scatter = ax.scatter([], [], s=200, c='red')

    def update(frame):
        ax.set_title(f'Step {frame}')
        positions = history[frame]
        if positions:
            y, x = zip(*positions)
            pips_scatter.set_offsets(np.c_[x, y])
        else:
            pips_scatter.set_offsets(np.c_[[], []])
        return pips_scatter,

    ani = animation.FuncAnimation(fig, update, frames=len(history), blit=True, repeat=False)

    # Save the animation as a GIF
    output_path = f"{outdir}/simulation.gif"
    writer = animation.PillowWriter(fps=10)
    ani.save(output_path, writer=writer)
    plt.close(fig)
    return output_path
