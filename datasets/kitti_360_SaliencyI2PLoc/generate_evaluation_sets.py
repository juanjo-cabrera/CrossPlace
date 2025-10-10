# PointNetVLAD datasets: based on Oxford RobotCar and Inhouse
# Code adapted from PointNetVLAD repo: https://github.com/mikacuy/pointnetvlad

import numpy as np
import pandas as pd
from sklearn.neighbors import KDTree
import pickle
import os
import sys
# Get the current script's directory
current_dir = os.path.dirname(os.path.abspath(__file__))
# Get the parent directory by going one level up
parent_dir = os.path.dirname(os.path.dirname(current_dir))
# Add the parent directory to sys.path
sys.path.append(parent_dir)
from config import PARAMS




def output_to_file(output, base_path, filename):
    file_path = os.path.join(base_path, filename)
    with open(file_path, 'wb') as handle:
        pickle.dump(output, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print("Done ", filename)


def construct_query_and_database_sets(base_path, df_test, df_database, output_name):    

    database_tree = KDTree(df_database[['x', 'y']])

    database = {}
    test = {}

    # compute the euclidean distance between the query and database first element, as an example:
    euclidean_distance = np.linalg.norm(
        np.array([df_test.iloc[0]['x'], df_test.iloc[0]['y']]) -
        np.array([df_database.iloc[0]['x'], df_database.iloc[0]['y']])
    )
    print("Euclidean distance between the first query and database: ", euclidean_distance)

    for index, row in df_database.iterrows():
        database[len(database.keys())] = {'query': row['file'], 'x': row['x'],
                                            'y': row['y']}
        
    for index, row in df_test.iterrows():
        test[len(test.keys())] = {'query': row['file'], 'x': row['x'],
                                    'y': row['y']}

    for key in range(len(test.keys())):
        coor = np.array([[test[key]["x"], test[key]["y"]]])
        index, _  = database_tree.query_radius(coor, r=PARAMS.distance_threshold, sort_results=True, return_distance=True)
        # indices of the positive matches in database i of each query (key) in test set j
        test[key][0] = index[0].tolist()

    output_to_file(database, base_path, output_name + '_database.pickle')
    output_to_file(test, base_path, output_name + '_query.pickle')


def generate_evaluation_sets():
    # For training and test data splits
    train_sequences = PARAMS.train_sequences
    validation_sequences = PARAMS.validation_sequences
    # test_sequences = PARAMS.test_sequences
    environments = ['urban', 'highway']
    for env in environments:
        if env == 'urban':
            evaluation_sequences = PARAMS.urban_evaluation_sequences
        elif env == 'highway':
            evaluation_sequences = PARAMS.highway_evaluation_sequences
        else:
            raise ValueError("Invalid environment specified.")
        print('Dataset root: {}'.format(PARAMS.dataset_folder))
        base_path = PARAMS.dataset_folder
        data_2d = PARAMS.input_2d
        data_3d = PARAMS.input_3d
        data_2d_raw = os.path.join(base_path, data_2d)
        data_3d_raw = os.path.join(base_path, data_3d)
        pose_dir = os.path.join(PARAMS.dataset_folder, 'data_poses')
        all_sequences = sorted(os.listdir(pose_dir))
        all_sequences_files_query2D = []
        all_sequences_files_database3D = []
        all_sequences_files_query3D = []
        all_sequences_files_database2D = []
        all_sequences_x_query2D= []
        all_sequences_y_query2D = []
        all_sequences_z_query2D = []
        all_sequences_x_database3D = []
        all_sequences_y_database3D = []
        all_sequences_z_database3D = []
        all_sequences_x_query3D = []
        all_sequences_y_query3D = []
        all_sequences_z_query3D = []
        all_sequences_x_database2D = []
        all_sequences_y_database2D = []
        all_sequences_z_database2D = []
            
        for sequence_folder in all_sequences:
            sequence = sequence_folder.split('_')[-2]
            if sequence in evaluation_sequences:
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

                # load poses
                poses = pd.read_csv(pose_file, header=None,
                            delim_whitespace=True).to_numpy()
                # X, Y, Z in Camera Init Frame | (We require Y and Z)
                xyz_poses = poses[:, [4, 8, 12]]   
                frames = list(poses[:,0].astype(int))
                
                data_queries_files_list = []
                data_queries_xyz_list = []
                data_database_files_list = []
                data_database_xyz_list = []
                i = 0
                for query_frame in queries_frames:
                    data_name = '%010d.jpeg' % query_frame
                    index = frames.index(query_frame)
                    data_queries_files_list.append(data_name)
                    data_queries_xyz_list.append(xyz_poses[index,:])
                for database_frame in database_frames:
                    data_name = '%010d.jpeg' % database_frame
                    index = frames.index(database_frame)
                    data_database_files_list.append(data_name)
                    data_database_xyz_list.append(xyz_poses[index,:])               

            
                data_queries_xyz = np.array(data_queries_xyz_list)
                data_database_xyz = np.array(data_database_xyz_list)
                # For 2D to 3D
                all_sequences_files_query2D.extend([os.path.join(data_2d_dir, file) for file in data_queries_files_list])
                all_sequences_files_database3D.extend([os.path.join(data_3d_dir, file) for file in data_database_files_list])
                all_sequences_x_query2D.extend(data_queries_xyz[:, 0])
                all_sequences_y_query2D.extend(data_queries_xyz[:, 1])
                all_sequences_z_query2D.extend(data_queries_xyz[:, 2])
                all_sequences_x_database3D.extend(data_database_xyz[:, 0])
                all_sequences_y_database3D.extend(data_database_xyz[:, 1])
                all_sequences_z_database3D.extend(data_database_xyz[:, 2])
                # For 3D to 2D
                all_sequences_files_query3D.extend([os.path.join(data_3d_dir, file) for file in data_queries_files_list])
                all_sequences_files_database2D.extend([os.path.join(data_2d_dir, file) for file in data_database_files_list])
                all_sequences_x_query3D.extend(data_queries_xyz[:, 0])
                all_sequences_y_query3D.extend(data_queries_xyz[:, 1])
                all_sequences_z_query3D.extend(data_queries_xyz[:, 2])
                all_sequences_x_database2D.extend(data_database_xyz[:, 0])
                all_sequences_y_database2D.extend(data_database_xyz[:, 1])
                all_sequences_z_database2D.extend(data_database_xyz[:, 2])
        # Construct dataframes for query and database

        df_query_2D = pd.DataFrame({'file': all_sequences_files_query2D, 'x': all_sequences_x_query2D, 'y': all_sequences_y_query2D, 'z': all_sequences_z_query2D})
        df_database_3D = pd.DataFrame({'file': all_sequences_files_database3D, 'x': all_sequences_x_database3D, 'y': all_sequences_y_database3D, 'z': all_sequences_z_database3D})
        df_query_3D = pd.DataFrame({'file': all_sequences_files_query3D, 'x': all_sequences_x_query3D, 'y': all_sequences_y_query3D, 'z': all_sequences_z_query3D})
        df_database_2D = pd.DataFrame({'file': all_sequences_files_database2D, 'x': all_sequences_x_database2D, 'y': all_sequences_y_database2D, 'z': all_sequences_z_database2D})

        # Construct query and database sets 2D to 3D
        construct_query_and_database_sets(base_path,  df_test=df_query_2D, df_database=df_database_3D, output_name=f'{env}_evaluation_query2D_to_database3D_saliency')
        # Construct query and database sets 3D to 2D
        construct_query_and_database_sets(base_path,  df_test=df_query_3D, df_database=df_database_2D, output_name=f'{env}_evaluation_query3D_to_database2D_saliency')

def generate_evaluation_sets_with_name():
    # For training and test data splits
    train_sequences = PARAMS.train_sequences
    validation_sequences = PARAMS.validation_sequences
    # test_sequences = PARAMS.test_sequences
    environments = ['urban', 'highway']
    for env in environments:
        if env == 'urban':
            evaluation_sequences = PARAMS.urban_evaluation_sequences
        elif env == 'highway':
            evaluation_sequences = PARAMS.highway_evaluation_sequences
        else:
            raise ValueError("Invalid environment specified.")
        print('Dataset root: {}'.format(PARAMS.dataset_folder))
        base_path = PARAMS.dataset_folder
        data_2d = PARAMS.input_2d
        data_3d = PARAMS.input_3d
        data_2d_raw = os.path.join(base_path, data_2d)
        data_3d_raw = os.path.join(base_path, data_3d)
        pose_dir = os.path.join(PARAMS.dataset_folder, 'data_poses')
        all_sequences = sorted(os.listdir(pose_dir))
        all_sequences_files_query2D = []
        all_sequences_files_database3D = []
        all_sequences_files_query3D = []
        all_sequences_files_database2D = []
        all_sequences_x_query2D= []
        all_sequences_y_query2D = []
        all_sequences_z_query2D = []
        all_sequences_x_database3D = []
        all_sequences_y_database3D = []
        all_sequences_z_database3D = []
        all_sequences_x_query3D = []
        all_sequences_y_query3D = []
        all_sequences_z_query3D = []
        all_sequences_x_database2D = []
        all_sequences_y_database2D = []
        all_sequences_z_database2D = []
            
        for sequence_folder in all_sequences:
            sequence = sequence_folder.split('_')[-2]
            if sequence in evaluation_sequences:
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

                # load poses
                poses = pd.read_csv(pose_file, header=None,
                            delim_whitespace=True).to_numpy()
                # X, Y, Z in Camera Init Frame | (We require Y and Z)
                xyz_poses = poses[:, [4, 8, 12]]   
                frames = list(poses[:,0].astype(int))
                
                data_queries_files_list = []
                data_queries_xyz_list = []
                data_database_files_list = []
                data_database_xyz_list = []
                i = 0
                for query_frame in queries_frames:
                    data_name = '%010d.jpeg' % query_frame
                    index = frames.index(query_frame)
                    data_queries_files_list.append(data_name)
                    data_queries_xyz_list.append(xyz_poses[index,:])
                for database_frame in database_frames:
                    data_name = '%010d.jpeg' % database_frame
                    index = frames.index(database_frame)
                    data_database_files_list.append(data_name)
                    data_database_xyz_list.append(xyz_poses[index,:])               

            
                data_queries_xyz = np.array(data_queries_xyz_list)
                data_database_xyz = np.array(data_database_xyz_list)
                # For 2D to 3D
                all_sequences_files_query2D.extend([os.path.join(data_2d_dir, file) for file in data_queries_files_list])
                all_sequences_files_database3D.extend([os.path.join(data_3d_dir, file) for file in data_database_files_list])
                all_sequences_x_query2D.extend(data_queries_xyz[:, 0])
                all_sequences_y_query2D.extend(data_queries_xyz[:, 1])
                all_sequences_z_query2D.extend(data_queries_xyz[:, 2])
                all_sequences_x_database3D.extend(data_database_xyz[:, 0])
                all_sequences_y_database3D.extend(data_database_xyz[:, 1])
                all_sequences_z_database3D.extend(data_database_xyz[:, 2])
                # For 3D to 2D
                all_sequences_files_query3D.extend([os.path.join(data_3d_dir, file) for file in data_queries_files_list])
                all_sequences_files_database2D.extend([os.path.join(data_2d_dir, file) for file in data_database_files_list])
                all_sequences_x_query3D.extend(data_queries_xyz[:, 0])
                all_sequences_y_query3D.extend(data_queries_xyz[:, 1])
                all_sequences_z_query3D.extend(data_queries_xyz[:, 2])
                all_sequences_x_database2D.extend(data_database_xyz[:, 0])
                all_sequences_y_database2D.extend(data_database_xyz[:, 1])
                all_sequences_z_database2D.extend(data_database_xyz[:, 2])
        # Construct dataframes for query and database

        df_query_2D = pd.DataFrame({'file': all_sequences_files_query2D, 'x': all_sequences_x_query2D, 'y': all_sequences_y_query2D, 'z': all_sequences_z_query2D})
        df_database_3D = pd.DataFrame({'file': all_sequences_files_database3D, 'x': all_sequences_x_database3D, 'y': all_sequences_y_database3D, 'z': all_sequences_z_database3D})
        df_query_3D = pd.DataFrame({'file': all_sequences_files_query3D, 'x': all_sequences_x_query3D, 'y': all_sequences_y_query3D, 'z': all_sequences_z_query3D})
        df_database_2D = pd.DataFrame({'file': all_sequences_files_database2D, 'x': all_sequences_x_database2D, 'y': all_sequences_y_database2D, 'z': all_sequences_z_database2D})

        # Construct query and database sets 2D to 3D
        construct_query_and_database_sets(base_path,  df_test=df_query_2D, df_database=df_database_3D, output_name=f'{env}_evaluation_query2D_to_database3D_saliency_{PARAMS.input_image}_{PARAMS.input_lidar}')
        # Construct query and database sets 3D to 2D
        construct_query_and_database_sets(base_path,  df_test=df_query_3D, df_database=df_database_2D, output_name=f'{env}_evaluation_query3D_to_database2D_saliency_{PARAMS.input_image}_{PARAMS.input_lidar}')

if __name__ == "__main__":
    generate_evaluation_sets()
    print("Evaluation sets generated successfully.")