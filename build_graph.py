""" Build the user-agnostic global trajectory flow map from the sequence data """
import os
import pickle
import math
import networkx as nx
import numpy as np
import pandas as pd
from tqdm import tqdm

def build_global_POI_checkin_graph(df, exclude_user=None):
    G = nx.DiGraph()
    users = list(set(df['user_id'].to_list()))
    if exclude_user in users: users.remove(exclude_user)
    loop = tqdm(users)
    for user_id in loop:
        user_df = df[df['user_id'] == user_id]
        # Add node (POI)
        for i, row in user_df.iterrows():
            node = row['POI_id']
            if node not in G.nodes():
                G.add_node(row['POI_id'],
                           checkin_cnt=1,
                           poi_catid=row['POI_catid'],
                           poi_catid_code=row['POI_catid_code'],
                           poi_catname=row['POI_catname'],
                           latitude=row['latitude'],
                           longitude=row['longitude'])
            else:
                G.nodes[node]['checkin_cnt'] += 1
        # Add edges (Check-in seq)
        previous_poi_id = 0
        for i, row in user_df[:-1].iterrows():
            poi_id = row['POI_id']
            # No edge for the begin of the seq or different traj
            if previous_poi_id == 0:
                previous_poi_id = poi_id
                continue
            # Add edges
            if G.has_edge(previous_poi_id, poi_id):
                G.edges[previous_poi_id, poi_id]['weight'] += 1
            else:  # Add new edge
                G.add_edge(previous_poi_id, poi_id, weight=1)
            previous_poi_id = poi_id
    return G


def build_global_ST_checkin_graph(df, exclude_user=None):
    G = nx.DiGraph()
    G2 = nx.DiGraph()
    users = list(set(df['user_id'].to_list()))
    if exclude_user in users: users.remove(exclude_user)
    loop = tqdm(users)
    for user_id in loop:
        user_df = df[df['user_id'] == user_id]
        # Add node (POI)
        for i, row in user_df.iterrows():
            node = row['POI_id']
            if node not in G.nodes():
                G.add_node(row['POI_id'],
                           checkin_cnt=1,
                           poi_catid=row['POI_catid'],
                           poi_catid_code=row['POI_catid_code'],
                           poi_catname=row['POI_catname'],
                           latitude=row['latitude'],
                           longitude=row['longitude'])
                G2.add_node(row['POI_id'],
                           checkin_cnt=1,
                           poi_catid=row['POI_catid'],
                           poi_catid_code=row['POI_catid_code'],
                           poi_catname=row['POI_catname'],
                           latitude=row['latitude'],
                           longitude=row['longitude'])
            else:
                G.nodes[node]['checkin_cnt'] += 1
                G2.nodes[node]['checkin_cnt'] += 1
        # Add edges (Check-in seq)
        previous_poi_id = 0
        for i, row in user_df.iterrows():
            poi_id = row['POI_id']
            lat = row['latitude']
            lon = row['longitude']
            dayshift = row['norm_day_shift']
            time = row['norm_relative_time']
            # No edge for the begin of the seq or different traj
            if previous_poi_id == 0:
                previous_poi_id = poi_id
                previous_lat = lat
                previous_lon = lon
                previous_time = time
                continue
            # Add edges
            if G.has_edge(previous_poi_id, poi_id):
                a = (math.sin(math.radians(lon / 2 - previous_lon / 2))) ** 2
                b = math.cos(lon * math.pi / 180) * math.cos(previous_lon * math.pi / 180) * (
                    math.sin((lat / 2 - previous_lat / 2) * math.pi / 180)) ** 2
                L = 2 * 6371.393 * math.asin((a + b) ** 0.5)
                T = time - previous_time
                if T < 0.2:
                    bonus = 1
                else:
                    bonus = 0.2/math.tanh(T)
                if L < 1:
                    Lbonus = 1
                else:
                    Lbonus =0.76/math.tanh(L)
                G.edges[previous_poi_id, poi_id]['weight'] += Lbonus
                G2.edges[previous_poi_id, poi_id]['weight'] += bonus
            else:  # Add new edge
                a = (math.sin(math.radians(lon / 2 - previous_lon / 2))) ** 2
                b = math.cos(lon * math.pi / 180) * math.cos(previous_lon * math.pi / 180) * (
                    math.sin((lat / 2 - previous_lat / 2) * math.pi / 180)) ** 2
                L = 2 * 6371.393 * math.asin((a + b) ** 0.5)
                T = time - previous_time
                if T < 0.2:
                    bonus = 1
                else:
                    bonus = 0.2/math.tanh(T)
                if L < 1:
                    Lbonus = 1
                else:
                    Lbonus =0.76/math.tanh(L)
                G.add_edge(previous_poi_id, poi_id, weight=Lbonus)
                G2.add_edge(previous_poi_id, poi_id, weight=bonus)
            previous_poi_id = poi_id
            previous_lat = lat
            previous_lon = lon
            previous_time = time
    return G,G2


def save_graph_to_csv(G1, G2, G3, dst_dir):
    # Save graph to an adj matrix file and a nodes file
    # Adj matrix file: edge from row_idx to col_idx with weight; Rows and columns are ordered according to nodes file.
    # Nodes file: node_name/poi_id, node features (category, location); Same node order with adj matrix.

    # Save adj matrix
    nodelist = G1.nodes()
    nodelist2 = G2.nodes()
    A = nx.adjacency_matrix(G1, nodelist=nodelist)
    A2 = nx.adjacency_matrix(G2, nodelist=nodelist2)
    A3 = nx.adjacency_matrix(G3, nodelist=nodelist2)

    # np.save(os.path.join(dst_dir, 'adj_mtx.npy'), A.todense())
    np.savetxt(os.path.join(dst_dir, 'graph_A1.csv'), A.todense(), delimiter=',')
    np.savetxt(os.path.join(dst_dir, 'graph_A2.csv'), A2.todense(), delimiter=',')
    np.savetxt(os.path.join(dst_dir, 'graph_A3.csv'), A3.todense(), delimiter=',')


    # Save nodes list
    nodes_data = list(G1.nodes.data())
    nodes_data2 = list(G2.nodes.data())# [(node_name, {attr1, attr2}),...]
    nodes_data3 = list(G3.nodes.data())

    with open(os.path.join(dst_dir, 'graph_X.csv'), 'w') as f:
        print('node_name/poi_id,checkin_cnt,poi_catid,poi_catid_code,poi_catname,latitude,longitude', file=f)
        for each in nodes_data:
            node_name = each[0]
            checkin_cnt = each[1]['checkin_cnt']
            poi_catid = each[1]['poi_catid']
            poi_catid_code = each[1]['poi_catid_code']
            poi_catname = each[1]['poi_catname']
            latitude = each[1]['latitude']
            longitude = each[1]['longitude']
            print(f'{node_name},{checkin_cnt},'
                  f'{poi_catid},{poi_catid_code},{poi_catname},'
                  f'{latitude},{longitude}', file=f)
    with open(os.path.join(dst_dir, 'graph_X2.csv'), 'w') as f:
        print('node_name/poi_id,checkin_cnt,poi_catid,poi_catid_code,poi_catname,latitude,longitude', file=f)
        for each in nodes_data2:
            node_name = each[0]
            checkin_cnt = each[1]['checkin_cnt']
            poi_catid = each[1]['poi_catid']
            poi_catid_code = each[1]['poi_catid_code']
            poi_catname = each[1]['poi_catname']
            latitude = each[1]['latitude']
            longitude = each[1]['longitude']
            print(f'{node_name},{checkin_cnt},'
                  f'{poi_catid},{poi_catid_code},{poi_catname},'
                  f'{latitude},{longitude}', file=f)

    with open(os.path.join(dst_dir, 'graph_X3.csv'), 'w') as f:
        print('node_name/poi_id,checkin_cnt,poi_catid,poi_catid_code,poi_catname,latitude,longitude', file=f)
        for each in nodes_data3:
            node_name = each[0]
            checkin_cnt = each[1]['checkin_cnt']
            poi_catid = each[1]['poi_catid']
            poi_catid_code = each[1]['poi_catid_code']
            poi_catname = each[1]['poi_catname']
            latitude = each[1]['latitude']
            longitude = each[1]['longitude']
            print(f'{node_name},{checkin_cnt},'
                  f'{poi_catid},{poi_catid_code},{poi_catname},'
                  f'{latitude},{longitude}', file=f)


def save_graph_to_pickle(G, G2, G3, dst_dir):
    pickle.dump(G, open(os.path.join(dst_dir, 'graph.pkl'), 'wb'))
    pickle.dump(G2, open(os.path.join(dst_dir, 'graph2.pkl'), 'wb'))
    pickle.dump(G3, open(os.path.join(dst_dir, 'graph3.pkl'), 'wb'))


def save_graph_edgelist(G, G2, G3, dst_dir):
    nodelist = G.nodes()
    node_id2idx = {k: v for v, k in enumerate(nodelist)}

    with open(os.path.join(dst_dir, 'graph_node_id2idx.txt'), 'w') as f:
        for i, node in enumerate(nodelist):
            print(f'{node}, {i}', file=f)

    with open(os.path.join(dst_dir, 'graph_edge.edgelist'), 'w') as f:
        for edge in nx.generate_edgelist(G, data=['weight']):
            src_node, dst_node, weight = edge.split(' ')
            print(f'{node_id2idx[src_node]} {node_id2idx[dst_node]} {weight}', file=f)

    nodelist2 = G2.nodes()
    node_id2idx2 = {k: v for v, k in enumerate(nodelist2)}

    with open(os.path.join(dst_dir, 'graph_node_id2idx2.txt'), 'w') as f:
        for i, node in enumerate(nodelist2):
            print(f'{node}, {i}', file=f)

    with open(os.path.join(dst_dir, 'graph_edge2.edgelist'), 'w') as f:
        for edge in nx.generate_edgelist(G2, data=['weight']):
            src_node, dst_node, weight = edge.split(' ')
            print(f'{node_id2idx2[src_node]} {node_id2idx2[dst_node]} {weight}', file=f)

    nodelist3 = G3.nodes()
    node_id2idx3 = {k: v for v, k in enumerate(nodelist3)}

    with open(os.path.join(dst_dir, 'graph_node_id2idx3.txt'), 'w') as f:
        for i, node in enumerate(nodelist3):
            print(f'{node}, {i}', file=f)

    with open(os.path.join(dst_dir, 'graph_edge3.edgelist'), 'w') as f:
        for edge in nx.generate_edgelist(G3, data=['weight']):
            src_node, dst_node, weight = edge.split(' ')
            print(f'{node_id2idx3[src_node]} {node_id2idx3[dst_node]} {weight}', file=f)


def load_graph_adj_mtx(path):
    """A.shape: (num_node, num_node), edge from row_index to col_index with weight"""
    A = np.loadtxt(path, delimiter=',')
    return A


def load_graph_node_features(path, feature1='checkin_cnt', feature2='poi_catid_code',
                             feature3='latitude', feature4='longitude'):
    """X.shape: (num_node, 4), four features: checkin cnt, poi cat, latitude, longitude"""
    df = pd.read_csv(path)
    rlt_df = df[[feature1, feature2, feature3, feature4]]
    X = rlt_df.to_numpy()

    return X


def print_graph_statisics(G):
    print(f"Num of nodes: {G.number_of_nodes()}")
    print(f"Num of edges: {G.number_of_edges()}")

    # Node degrees (mean and percentiles)
    node_degrees = [each[1] for each in G.degree]
    print(f"Node degree (mean): {np.mean(node_degrees):.2f}")
    for i in range(0, 101, 20):
        print(f"Node degree ({i} percentile): {np.percentile(node_degrees, i)}")

    # Edge weights (mean and percentiles)
    edge_weights = []
    for n, nbrs in G.adj.items():
        for nbr, attr in nbrs.items():
            weight = attr['weight']
            edge_weights.append(weight)
    print(f"Edge frequency (mean): {np.mean(edge_weights):.2f}")
    for i in range(0, 101, 20):
        print(f"Edge frequency ({i} percentile): {np.percentile(edge_weights, i)}")


if __name__ == '__main__':
    dst_dir = r'datasets/NYC'

    # Build POI checkin trajectory graph
    train_df = pd.read_csv(os.path.join(dst_dir, 'NYC.csv'))
    print('Build global POI checkin graph -----------------------------------')
    G = build_global_POI_checkin_graph(train_df)
    G2, G3 = build_global_ST_checkin_graph(train_df)
    # Save graph to disk
    save_graph_to_pickle(G, G2, G3, dst_dir=dst_dir)
    save_graph_to_csv(G, G2, G3, dst_dir=dst_dir)
    save_graph_edgelist(G, G2, G3, dst_dir=dst_dir)
