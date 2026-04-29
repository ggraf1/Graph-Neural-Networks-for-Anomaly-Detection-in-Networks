# GNN Anomaly Detection Case Study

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

![Anomaly Visualization](anomalies.png)

As shown in the visualization, the anomalous nodes (red) generally have larger sizes, indicating that the GNN model successfully assigned higher anomaly scores to these nodes due to their unusual dense connection pattern compared to the rest of the sparse network.
