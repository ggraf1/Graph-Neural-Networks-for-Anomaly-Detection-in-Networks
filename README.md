# Graph-Neural-Networks-for-Anomaly-Detection-in-Networks
complex network structures, demonstrating advanced skills in graph data processing, GNN architecture design, and unsupervised learning for security or fraud detection.

## GNN-based Anomaly Detection
This project uses Graph Neural Networks (GNNs) for anomaly detection.

### Architecture
The core architecture is based on a **Graph Autoencoder (GAE)**, located in `models/graph.py`. The GAE uses a 2-layer Graph Convolutional Network (GCN) as an encoder to compress node features and the graph structure into a lower-dimensional latent representation. A decoder then attempts to reconstruct the original graph from these representations.

### Anomaly Scoring Methodology
The anomaly score for each node is calculated based on the reconstruction error. The underlying assumption is that normal nodes adhere to the general structural patterns of the network and are therefore easily reconstructed by the autoencoder. In contrast, anomalous nodes (e.g., those forming unusual dense subgraphs) deviate from these patterns and result in higher reconstruction errors.
The specific score per node is defined as the average reconstruction error (1 - reconstructed edge probability) across all its observed edges.

### Case Study Results
A case study (`run_case_study.py`) demonstrates this approach on a synthetic dataset featuring a sparse random graph with an injected dense clique acting as an anomaly. The model successfully identifies the anomaly, assigning higher scores to nodes within the clique. Detailed visualizations and findings are available in the generated `report.md` and `anomalies.png`.
