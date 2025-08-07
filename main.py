import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

# Synthetic Data Generation
def generate_synthetic_data(num_samples=1000):
    data = {
        'age': np.random.randint(18, 70, num_samples),
        'income': np.random.normal(50000, 20000, num_samples),
        'credit_score': np.random.randint(300, 850, num_samples),
        'alternative_data_1': np.random.rand(num_samples),
        'alternative_data_2': np.random.rand(num_samples),
        'default': np.random.choice([0, 1], num_samples, p=[0.8, 0.2])  # 20% default rate
    }
    df = pd.DataFrame(data)
    return df

# Graph Neural Network Model
class GCN(torch.nn.Module):
    def __init__(self, num_node_features, hidden_channels):
        super(GCN, self).__init__()
        torch.manual_seed(12345)
        self.conv1 = GCNConv(num_node_features, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, 1)  # Output 1 for binary classification

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return torch.sigmoid(x) # Output probability

def create_graph_data(df, features):
    # Node features: Standardized features
    node_features = torch.tensor(df[features].values, dtype=torch.float)

    # Create a fully connected graph (for simplicity)
    num_nodes = len(df)
    row, col = [], []
    for i in range(num_nodes):
        for j in range(num_nodes):
            if i != j:
                row.append(i)
                col.append(j)
    edge_index = torch.tensor([row, col], dtype=torch.long)

    # Labels
    labels = torch.tensor(df['default'].values, dtype=torch.float).reshape(-1, 1) # Reshape for consistency

    data = Data(x=node_features, edge_index=edge_index, y=labels)
    return data

# Main script
if __name__ == "__main__":
    # 1. Data Generation
    df = generate_synthetic_data()

    # 2. Feature Selection and Preprocessing
    features = ['age', 'income', 'credit_score', 'alternative_data_1', 'alternative_data_2']
    X = df[features]
    y = df['default']

    # Scale the features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    df[features] = X_scaled

    # 3. Data Splitting
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    df_train = df.iloc[train_index := X_train.sum(axis=1) != 0] # Dummy index assignment to avoid errors
    df_test = df.iloc[test_index := X_test.sum(axis=1) != 0]

    # 4. Graph Data Creation
    train_data = create_graph_data(df_train, features)
    test_data = create_graph_data(df_test, features)

    # 5. Model Training
    model = GCN(num_node_features=len(features), hidden_channels=16)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = torch.nn.BCELoss()

    def train():
        model.train()
        optimizer.zero_grad()
        out = model(train_data.x, train_data.edge_index)
        loss = criterion(out, train_data.y)
        loss.backward()
        optimizer.step()
        return loss

    def test(data):
        model.eval()
        out = model(data.x, data.edge_index)
        return out.detach().numpy(), data.y.numpy()

    for epoch in range(100):
        loss = train()
        if epoch % 10 == 0:
            print(f'Epoch {epoch}: Loss = {loss.item():.4f}')

    # 6. Model Evaluation
    predictions, true_labels = test(test_data)
    auc = roc_auc_score(true_labels, predictions)
    print(f'Test AUC: {auc:.4f}')