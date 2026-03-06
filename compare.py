import faiss
import sklearn
import sklearn.cluster as cluster
import numpy as np


def faiss_dbscan(
        data : np.ndarray,
        index,
        eps:float,
        min_samples:int,
        pre_batch_size:int,
        process_batch_size:int,
        ):


    n_samples,dim = data.shape


    is_densisty = np.zeros(shape=(n_samples,),dtype= np.bool)
    labels = - np.ones(shape=(n_samples,),dtype = np.int32)
    n_points_in_eps = np.zeros((n_samples,))
    start = 0
    while start < n_samples:
        end = min(start + pre_batch_size, n_samples)
        indices = np.arange(start,end)
        q_vector = data[start:end]
        D,I = index.search(q_vector, min_samples)
        densisty_mask = D[:,-1] <= eps
        densisty_indices = indices[densisty_mask]
        is_densisty[densisty_indices] = True

        not_densisty_indices = indices[~densisty_mask]
        n_points_in_eps[not_densisty_indices] = (D[~densisty_mask,:] <= eps).sum(axis=1)
        start += pre_batch_size
        
    cluster_id = 0
    for i in range(n_samples):
        if labels[i] != -1:
            continue
        if not is_densisty[i]:
            continue

        indices = np.array([i])
        labels[i] = cluster_id
        while indices.size != 0:
            end = min(process_batch_size,indices.shape[0])
            if end == indices.shape[0]:
                q_indices = indices 
                indices = np.array([])
            else:
                q_indices = indices[:end]
                indices = indices[end:]

            q_vector = data[q_indices]

            limits,_,I = index.range_search(q_vector,eps)

            unique_I = np.unique(I)

            densisty_mask = is_densisty[unique_I]
            unvisted_mask = labels[unique_I] == -1
            print(unvisted_mask.shape)
            print(densisty_mask.shape)
            next_neighbors = unique_I[densisty_mask & unvisted_mask]

            n_points = np.diff(limits)
            n_points_in_eps[q_indices] = n_points

            labels[unique_I[unvisted_mask]] = cluster_id

            if next_neighbors.size == 0:
                continue
            if indices.size == 0:
                indices = next_neighbors
            else:
                indices = np.concatenate((indices,next_neighbors))
            indices.sort()

        cluster_id += 1



    return labels, n_points_in_eps

    
if __name__ == "__main__":
    n_features = 256
    data,Y = sklearn.datasets.make_blobs(n_samples = 1000, n_features = n_features,
                                centers = 40)

    index = faiss.index_factory(n_features, "HNSW64")

    index.add(data)

    labels, n_points_in_eps = faiss_dbscan(
        data,
        index,
        eps = 450,
        min_samples=5,
        pre_batch_size = 100,
        process_batch_size = 100
        )
    print(labels.shape)
    print(np.unique(labels))
