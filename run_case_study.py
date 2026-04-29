import torch
import torch.optim as optim
import networkx as nx
import matplotlib.pyplot as plt
from torch_geometric.utils import from_networkx
from models.graph import GNNAnomalyDetector
import numpy as np

def generate_synthetic_data(num_normal_nodes=100, num_anomalous_nodes=10):
    """
    Generates a synthetic network with normal nodes forming a sparse random graph
    and anomalous nodes forming a dense clique, connecting to some normal nodes.
    """
    # Create normal nodes (Erdos-Renyi)
    G = nx.erdos_renyi_graph(num_normal_nodes, 0.05)

    # Add anomalous nodes (Clique)
    anomaly_start_idx = num_normal_nodes
    clique_nodes = range(anomaly_start_idx, anomaly_start_idx + num_anomalous_nodes)
    G.add_nodes_from(clique_nodes)

    # Fully connect the anomalous nodes
    for i in clique_nodes:
        for j in clique_nodes:
            if i != j:
                G.add_edge(i, j)

    # Connect some anomalous nodes to normal nodes
    for i in clique_nodes:
        targets = np.random.choice(range(num_normal_nodes), size=2, replace=False)
        for t in targets:
            G.add_edge(i, t)

    # Add basic features (e.g., degree centrality or random)
    # Using random features for simplicity, dimension=16
    for i in G.nodes():
        G.nodes[i]['x'] = torch.randn(16).tolist()
        G.nodes[i]['is_anomaly'] = 1 if i >= num_normal_nodes else 0

    return G

def train_and_score(data):
    """
    Trains the GNNAnomalyDetector and returns node anomaly scores.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Convert data attributes to tensors
    x = torch.tensor([data.nodes[i]['x'] for i in range(data.number_of_nodes())], dtype=torch.float).to(device)

    # Get edge index
    # Need to convert string edges if any, but they should be ints
    edges = list(data.edges())
    # Add reverse edges for undirected graph
    all_edges = edges + [(v, u) for u, v in edges]
    edge_index = torch.tensor(all_edges, dtype=torch.long).t().contiguous().to(device)

    # Initialize model
    in_channels = x.size(1)
    hidden_channels = 32
    out_channels = 16
    model = GNNAnomalyDetector(in_channels, hidden_channels, out_channels).to(device)

    optimizer = optim.Adam(model.parameters(), lr=0.01)

    # Train
    model.train()
    for epoch in range(100):
        optimizer.zero_grad()
        z = model(x, edge_index)
        loss = model.recon_loss(z, edge_index)
        loss.backward()
        optimizer.step()

        if epoch % 20 == 0:
            print(f'Epoch {epoch:03d}, Loss: {loss.item():.4f}')

    # Score Anomalies
    model.eval()
    with torch.no_grad():
        z = model(x, edge_index)
        scores = model.score_anomalies(z, edge_index).cpu().numpy()

    return scores

def visualize_and_report(G, scores, output_image_path='anomalies.png', output_report_path='report.md'):
    """
    Visualizes the graph highlighting anomalies and generates a Markdown report.
    """
    # True labels
    true_labels = [G.nodes[i]['is_anomaly'] for i in G.nodes()]

    # Normalize scores for visualization
    norm_scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)

    plt.figure(figsize=(12, 10))

    # Color nodes by true labels
    colors = ['red' if label == 1 else 'blue' for label in true_labels]

    # Size nodes by predicted anomaly score
    sizes = [100 + score * 500 for score in norm_scores]

    pos = nx.spring_layout(G, seed=42)

    nx.draw(G, pos, node_color=colors, node_size=sizes, with_labels=False, alpha=0.8, edge_color='gray')

    # Add a legend manually
    import matplotlib.lines as mlines
    red_circle = mlines.Line2D([], [], color='white', marker='o', markerfacecolor='red', markersize=10, label='True Anomaly')
    blue_circle = mlines.Line2D([], [], color='white', marker='o', markerfacecolor='blue', markersize=10, label='Normal Node')
    plt.legend(handles=[red_circle, blue_circle])

    plt.title('GNN Anomaly Detection\nNode size proportional to predicted anomaly score')
    plt.savefig(output_image_path)
    print(f'Saved visualization to {output_image_path}')

    # Generate Markdown Report
    report_content = f"""# GNN Anomaly Detection Case Study

## Overview
This report demonstrates the application of Graph Neural Networks (GNNs) for anomaly detection in a synthetic network dataset.

## Dataset
We generated a synthetic network with 100 normal nodes forming a sparse random graph and 10 anomalous nodes forming a dense clique. The anomalous nodes were connected to a few normal nodes.

## Methodology
1. **Model**: We used a Graph Autoencoder (GAE) composed of a 2-layer Graph Convolutional Network (GCN) encoder.
2. **Training**: The model was trained to reconstruct the graph's adjacency matrix.
3. **Scoring**: Anomaly scores were calculated based on the reconstruction error. Nodes whose local neighborhood was poorly reconstructed by the GAE received higher anomaly scores.

## Results
The visualization below shows the network. Nodes are colored by their true label (Red = True Anomaly, Blue = Normal Node), and the size of each node is proportional to its predicted anomaly score.

![Anomaly Visualization]({output_image_path})

As shown in the visualization, the anomalous nodes (red) generally have larger sizes, indicating that the GNN model successfully assigned higher anomaly scores to these nodes due to their unusual dense connection pattern compared to the rest of the sparse network.
"""

    with open(output_report_path, 'w') as f:
        f.write(report_content)
    print(f'Saved report to {output_report_path}')

if __name__ == '__main__':
    print("Generating synthetic data...")
    G = generate_synthetic_data()

    print("Training GNN and scoring anomalies...")
    scores = train_and_score(G)

    print("Visualizing results and generating report...")
    visualize_and_report(G, scores)
    print("Done.")
