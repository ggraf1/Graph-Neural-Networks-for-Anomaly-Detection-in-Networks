import torch
import torch.nn as torch_nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GAE

class GCNEncoder(torch_nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(GCNEncoder, self).__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return x

class GNNAnomalyDetector(torch_nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(GNNAnomalyDetector, self).__init__()
        self.encoder = GCNEncoder(in_channels, hidden_channels, out_channels)
        self.model = GAE(self.encoder)

    def forward(self, x, edge_index):
        # The encoder maps node features to a lower dimensional representation
        z = self.model.encode(x, edge_index)
        return z

    def decode(self, z, edge_index):
        # Decode the embeddings to reconstruct the edges
        return self.model.decode(z, edge_index)

    def recon_loss(self, z, pos_edge_index):
        # Calculates the reconstruction loss for positive edges
        return self.model.recon_loss(z, pos_edge_index)

    def score_anomalies(self, z, edge_index):
        """
        Calculates an anomaly score for each node based on the reconstruction error.
        Nodes with higher reconstruction errors are considered more anomalous.
        """
        node_scores = torch.zeros(z.size(0), device=z.device)
        edge_probs = self.decode(z, edge_index)

        # Reconstructed error for each edge (1 - prob)
        edge_errors = 1.0 - edge_probs

        # Aggregate errors to nodes using vectorized scatter_add
        src = edge_index[0]
        dst = edge_index[1]

        # Add error to both source and target node
        node_scores.scatter_add_(0, src, edge_errors)
        node_scores.scatter_add_(0, dst, edge_errors)

        # Normalize by degree (number of edges per node)
        # to get average reconstruction error per edge for each node
        degrees = torch.bincount(edge_index.flatten(), minlength=z.size(0))
        # Add epsilon to prevent division by zero
        node_scores = node_scores / (degrees.float() + 1e-6)

        return node_scores
