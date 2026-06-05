import matplotlib.pyplot as plt

def plot_feature_importance(scores, names):
    plt.bar(names, scores)
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.show()
