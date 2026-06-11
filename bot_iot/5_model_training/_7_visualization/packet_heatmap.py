import matplotlib.pyplot as plt

def plot_packet_heatmap(attr):
    plt.imshow(attr, aspect="auto", cmap="hot")
    plt.colorbar()
    plt.show()
