import numpy as np
import os
import sys
# Get the current script's directory
current_dir = os.path.dirname(os.path.abspath(__file__))
# Get the parent directory by going one level up
parent_dir = os.path.dirname(os.path.dirname(current_dir))
# Add the parent directory to sys.path
sys.path.append(parent_dir)
from config import PARAMS
import pandas as pd
from sklearn.neighbors import KDTree
import pickle
import tqdm


from datasets.base_datasets import TrainingTuple


# For training and test data splits
train_sequences = PARAMS.train_sequences
validation_sequences = PARAMS.validation_sequences
test_sequences = PARAMS.test_sequences
trainining_only_with_2D = False
trainining_only_with_3D = False

def construct_query_dict(df_centroids, base_path, filename, ind_nn_r, ind_r_r=50):
    # ind_nn_r: threshold for positive examples
    # ind_r_r: threshold for negative examples
    # Baseline dataset parameters in the original PointNetVLAD code: ind_nn_r=10, ind_r=50
    # Refined dataset parameters in the original PointNetVLAD code: ind_nn_r=12.5, ind_r=50
    tree = KDTree(df_centroids[['x', 'y']])
    ind_nn = tree.query_radius(df_centroids[['x', 'y']], r=ind_nn_r)
    ind_r = tree.query_radius(df_centroids[['x', 'y']], r=ind_r_r)
    queries = {}
    for anchor_ndx in range(len(ind_nn)):
        anchor_pos = np.array(df_centroids.iloc[anchor_ndx][['x', 'y']])
        query = df_centroids.iloc[anchor_ndx]["file"]
       

        positives = ind_nn[anchor_ndx]
        non_negatives = ind_r[anchor_ndx]

        positives = positives[positives != anchor_ndx]
        # Sort ascending order
        positives = np.sort(positives)
        non_negatives = np.sort(non_negatives)

        # Tuple(id: int, timestamp: int, rel_scan_filepath: str, positives: List[int], non_negatives: List[int])
        queries[anchor_ndx] = TrainingTuple(id=anchor_ndx, rel_scan_filepath=query,
                                            positives=positives, non_negatives=non_negatives, position=anchor_pos)

    file_path = os.path.join(base_path, filename)
    with open(file_path, 'wb') as handle:
        pickle.dump(queries, handle, protocol=pickle.HIGHEST_PROTOCOL)

    print("Done ", filename)


def generate_training_sets():
    train_sequences = PARAMS.train_sequences
    validation_sequences = PARAMS.validation_sequences
    test_sequences = PARAMS.test_sequences
    print('Dataset root: {}'.format(PARAMS.dataset_folder))
    base_path = PARAMS.dataset_folder
    data_2d = PARAMS.input_2d
    data_3d = PARAMS.input_3d
    data_2d_raw = os.path.join(base_path, data_2d)
    data_3d_raw = os.path.join(base_path, data_3d)
    pose_dir = os.path.join(PARAMS.dataset_folder, 'data_poses')
    all_sequences = sorted(os.listdir(pose_dir))
    all_sequences_files_train = []
    all_sequences_files_validation = []
    all_sequences_x_train = []
    all_sequences_y_train = []
    all_sequences_z_train = []
    all_sequences_x_validation = []
    all_sequences_y_validation = []
    all_sequences_z_validation = []
    
    for sequence_folder in all_sequences:
        sequence = sequence_folder.split('_')[-2]
        if sequence in train_sequences:
            sequence = '2013_05_28_drive_' + sequence + '_sync'
            print("Sequence: ", sequence)
            pose_dir = os.path.join(PARAMS.dataset_folder, 'data_poses', sequence_folder)
            data_2d_dir = os.path.join(data_2d_raw, sequence, PARAMS.input_image, PARAMS.data_2d)
            data_3d_dir = os.path.join(data_3d_raw, sequence, PARAMS.input_lidar, PARAMS.data_3d)
            pose_file = os.path.join(pose_dir, "poses.txt")

            # SaliencyI2PLoc protocol for data splitting
            queries_file = os.path.join(PARAMS.dataset_folder, 'SaliencyI2PLoc-DataSplitting', sequence_folder, 'query.csv')
            database_file = os.path.join(PARAMS.dataset_folder, 'SaliencyI2PLoc-DataSplitting', sequence_folder, 'database.csv')
            queries = pd.read_csv(queries_file)
            queries_frames = [int(x.replace('a', '')) for x in queries['key']]
            queries_files = list(queries['key'].apply(lambda x: '%010d.jpeg' % int(x.replace('a', ''))))
            #queries_x = queries['east'].to_numpy()
            #queries_y = queries['north'].to_numpy()
            # csv positions does not match with the poses.txt
            # load database with the following header: ,key,east,north
            database = pd.read_csv(database_file)
            database_frames = [int(x.replace('a', '')) for x in database['key']]
            database_files = list(database['key'].apply(lambda x: '%010d.jpeg' % int(x.replace('a', ''))))
            #database_x = database['east'].to_numpy()
            #database_y = database['north'].to_numpy()
            # csv positions does not match with the poses.txt

            # train_frames is both queries and database 
            train_frames = sorted(queries_frames + database_frames)
            # load poses
            all_poses = pd.read_csv(pose_file, header=None,
                        delim_whitespace=True).to_numpy()
            # X, Y, Z in Camera Init Frame | (We require Y and Z)
            xyz_poses = all_poses[:, [4, 8, 12]]        
            all_frames = list(all_poses[:,0].astype(int))
            data_2d_files_list = []
            data_3d_files_list = []
            xyz_train_poses_list = []
            for frame in train_frames:
                index = all_frames.index(frame)
                data_name = '%010d.jpeg' % frame
                # check if file exists
                if not os.path.exists(os.path.join(data_2d_dir, data_name)) or not os.path.exists(os.path.join(data_3d_dir, data_name)):
                    print("File not found: ", os.path.join(data_2d_dir, data_name))
                    print("File not found: ", os.path.join(data_3d_dir, data_name))
                    continue
                data_2d_files_list.append(data_name)
                data_3d_files_list.append(data_name)     
                xyz_train_poses_list.append(xyz_poses[index,:])       
            # translation_poses_list to array
            translation_poses = np.array(xyz_train_poses_list)
            
            if trainining_only_with_2D:
                all_sequences_files_train.extend([os.path.join(data_2d_dir, file) for file in data_2d_files_list])
                all_sequences_y_train.extend(translation_poses[:, 0])
                all_sequences_y_train.extend(translation_poses[:, 1])
                all_sequences_z_train.extend(translation_poses[:, 2])
            elif trainining_only_with_3D:
                all_sequences_files_train.extend([os.path.join(data_3d_dir, file) for file in data_3d_files_list])
                all_sequences_x_train.extend(translation_poses[:, 0])
                all_sequences_y_train.extend(translation_poses[:, 1])
                all_sequences_z_train.extend(translation_poses[:, 2])
            else:
                all_sequences_files_train.extend([os.path.join(data_2d_dir, file) for file in data_2d_files_list])
                all_sequences_files_train.extend([os.path.join(data_3d_dir, file) for file in data_3d_files_list])
                all_sequences_x_train.extend(translation_poses[:, 0])
                all_sequences_y_train.extend(translation_poses[:, 1])
                all_sequences_z_train.extend(translation_poses[:, 2])
                all_sequences_x_train.extend(translation_poses[:, 0])
                all_sequences_y_train.extend(translation_poses[:, 1])
                all_sequences_z_train.extend(translation_poses[:, 2])

        elif sequence in validation_sequences:
            sequence = '2013_05_28_drive_' + sequence + '_sync'
            print("Sequence: ", sequence)
            pose_dir = os.path.join(PARAMS.dataset_folder, 'data_poses', sequence_folder)            
            data_2d_dir = os.path.join(data_2d_raw, sequence, PARAMS.input_image, PARAMS.data_2d)
            data_3d_dir = os.path.join(data_3d_raw, sequence, PARAMS.input_lidar, PARAMS.data_3d)
            pose_file = os.path.join(pose_dir, "poses.txt")
            
            # SaliencyI2PLoc protocol for data splitting
            queries_file = os.path.join(PARAMS.dataset_folder, 'SaliencyI2PLoc-DataSplitting', sequence_folder, 'query_val.csv')
            database_file = os.path.join(PARAMS.dataset_folder, 'SaliencyI2PLoc-DataSplitting', sequence_folder, 'database_val.csv')
            queries = pd.read_csv(queries_file)
            queries_frames = [int(x.replace('a', '')) for x in queries['key']]
            queries_files = list(queries['key'].apply(lambda x: '%010d.jpeg' % int(x.replace('a', ''))))
            #queries_x = queries['east'].to_numpy()
            #queries_y = queries['north'].to_numpy()
            # csv positions does not match with the poses.txt
            # load database with the following header: ,key,east,north
            database = pd.read_csv(database_file)
            database_frames = [int(x.replace('a', '')) for x in database['key']]
            database_files = list(database['key'].apply(lambda x: '%010d.jpeg' % int(x.replace('a', ''))))
            #database_x = database['east'].to_numpy()
            #database_y = database['north'].to_numpy()
            # csv positions does not match with the poses.txt

            # validation_frames is both queries and database 
            validation_frames = sorted(queries_frames + database_frames)
            # load poses
            all_poses = pd.read_csv(pose_file, header=None,
                        delim_whitespace=True).to_numpy()
            # X, Y, Z in Camera Init Frame | (We require Y and Z)
            xyz_poses = all_poses[:, [4, 8, 12]]        
            all_frames = list(all_poses[:,0].astype(int))
            data_2d_files_list = []
            data_3d_files_list = []            
            xyz_validation_poses_list = []
            for frame in validation_frames:
                index = all_frames.index(frame)
                data_name = '%010d.jpeg' % frame
                # check if file exists
                if not os.path.exists(os.path.join(data_2d_dir, data_name)) or not os.path.exists(os.path.join(data_3d_dir, data_name)):
                    print("File not found: ", os.path.join(data_2d_dir, data_name))
                    print("File not found: ", os.path.join(data_3d_dir, data_name))
                    continue
                data_2d_files_list.append(data_name)
                data_3d_files_list.append(data_name)     
                xyz_validation_poses_list.append(xyz_poses[index,:])

            # translation_poses_list to array
            translation_poses = np.array(xyz_validation_poses_list)
 
            if trainining_only_with_2D:
                all_sequences_files_validation.extend([os.path.join(data_2d_dir, file) for file in data_2d_files_list])
                all_sequences_x_validation.extend(translation_poses[:, 0])
                all_sequences_y_validation.extend(translation_poses[:, 1])
                all_sequences_z_validation.extend(translation_poses[:, 2])
            elif trainining_only_with_3D:
                all_sequences_files_validation.extend([os.path.join(data_3d_dir, file) for file in data_3d_files_list])
                all_sequences_x_validation.extend(translation_poses[:, 0])
                all_sequences_y_validation.extend(translation_poses[:, 1])
                all_sequences_z_validation.extend(translation_poses[:, 2])
            else:
                all_sequences_files_validation.extend([os.path.join(data_2d_dir, file) for file in data_2d_files_list])
                all_sequences_files_validation.extend([os.path.join(data_3d_dir, file) for file in data_3d_files_list])
                all_sequences_x_validation.extend(translation_poses[:, 0])
                all_sequences_y_validation.extend(translation_poses[:, 1])
                all_sequences_z_validation.extend(translation_poses[:, 2])

                all_sequences_x_validation.extend(translation_poses[:, 0])
                all_sequences_y_validation.extend(translation_poses[:, 1])
                all_sequences_z_validation.extend(translation_poses[:, 2])



    df_train = pd.DataFrame({'file': all_sequences_files_train, 'x': all_sequences_x_train, 'y': all_sequences_y_train, 'z': all_sequences_z_train})
    df_validation = pd.DataFrame({'file': all_sequences_files_validation, 'x': all_sequences_x_validation, 'y': all_sequences_y_validation, 'z': all_sequences_z_validation})

            
    # ind_nn_r is a threshold for positive elements
    if trainining_only_with_2D:
        construct_query_dict(df_train, base_path, "training_queries2D_saliency.pickle", ind_nn_r=10)
        construct_query_dict(df_validation, base_path, "validation_queries2D_saliency.pickle", ind_nn_r=10)
    elif trainining_only_with_3D:
        construct_query_dict(df_train, base_path, "training_queries3D_saliency.pickle", ind_nn_r=10)
        construct_query_dict(df_validation, base_path, "validation_queries3D_saliency.pickle", ind_nn_r=10)
    else:
        construct_query_dict(df_train, base_path, "training_queries_saliency.pickle", ind_nn_r=10)
        construct_query_dict(df_validation, base_path, "validation_queries_saliency.pickle", ind_nn_r=10)

if __name__ == "__main__":
    generate_training_sets()
    print("Training sets generated successfully.")