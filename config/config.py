import yaml
import os
current_directory = os.path.dirname(os.path.realpath(__file__))
class Config():
    def __init__(self, yaml_file=os.path.join(current_directory, 'general_parameters.yaml')):
        # print(current_directory)
        # print(os.path.join(current_directory, 'general_parameters.yaml'))
        # # print(os.path.dirname(os.path.realpath(__file__)))
        # print(os.getcwd())
        with open(yaml_file) as file:
            config = yaml.load(file, Loader=yaml.FullLoader)
            print(config)

            self.dataset_folder = config.get('dataset_folder')
            self.train_sequences = config.get('train_sequences')
            self.validation_sequences = config.get('validation_sequences')
            self.evaluation_sequences = config.get('evaluation_sequences')
            self.test_sequences = config.get('test_sequences')
            self.urban_evaluation_sequences = config.get('urban_evaluation_sequences')
            self.highway_evaluation_sequences= config.get('highway_evaluation_sequences')
            self.urban_test_sequences = config.get('urban_test_sequences')
            self.highway_test_sequences = config.get('highway_test_sequences')
            self.output_image_width = config.get('output_image').get('width')
            self.output_image_height = config.get('output_image').get('height')
            self.input_image = config.get('input_image')
            self.input_lidar = config.get('input_lidar')
            self.input_2d = config.get('input_2D')
            self.input_3d = config.get('input_3D')
            self.data_2d = config.get('data_2D')
            self.data_3d = config.get('data_3D')
            self.use_3_channels = config.get('use_3_channels')
            self.combine_with_intensity = config.get('combine_with_intensity')
            self.use_semantic_depth = config.get('use_semantic_depth')
            self.use_semantic_depth_intensity = config.get('use_semantic_depth_intensity')
            self.use_semantic_intensity = config.get('use_semantic_intensity')
            self.use_depth_intensity = config.get('use_depth_intensity')   
            self.sem_image = config.get('sem_image')
            self.sem_lidar = config.get('sem_lidar')         
            self.intensity_image = config.get('intensity_image')
            self.intensity_lidar = config.get('intensity_lidar')


            self.cuda_device = config.get('cuda_device')
            self.fusion_method = config.get('fusion_method')
            self.use_rgb = config.get('use_rgb')
            self.image_path = config.get('image_path')
            self.lidar2image_ndx_path = config.get('lidar2image_ndx_path')
            self.use_cloud = config.get('use_cloud')
            self.train_method = config.get('train_method')

            self.num_points = config.get('num_points')
            self.quantization_size = config.get('quantization_size')
            self.normalize_pcd = config.get('normalize_pcd')
            self.num_workers = config.get('num_workers')
            self.batch_size = config.get('batch_size')
            self.batch_size_limit = config.get('batch_size_limit')
            self.batch_expansion_rate = config.get('batch_expansion_rate')
            self.batch_expansion_th = config.get('batch_expansion_th')
            self.batch_split_size = config.get('batch_split_size')
            self.val_batch_size = config.get('val_batch_size')

            self.optimizer = config.get('optimizer')
            self.initial_lr = config.get('initial_lr')
            self.scheduler = config.get('scheduler')
            self.aug_mode = config.get('aug_mode')
            self.weight_decay = config.get('weight_decay')
            self.loss = config.get('loss')
            self.margin = config.get('margin')
            self.tau1 = config.get('tau1')
            self.positives_per_query = config.get('positives_per_query')
            self.similarity = config.get('similarity')
            self.normalize_embeddings = config.get('normalize_embeddings')

            self.protocol = config.get('protocol')

            if self.protocol == 'baseline':
                self.epochs = config.get('baseline').get('epochs')
                self.scheduler_milestones = config.get('baseline').get('scheduler_milestones')
                self.train_file = config.get('baseline').get('train_file')
                self.val_file = config.get('baseline').get('val_file')
            elif self.protocol == 'refined':
                self.epochs = config.get('refined').get('epochs')
                self.scheduler_milestones = config.get('refined').get('scheduler_milestones')
                self.train_file = config.get('refined').get('train_file')
                self.val_file = config.get('refined').get('val_file')          

            self.print_model_info = config.get('print').get('model_info')
            self.print_model_parameters = config.get('print').get('number_of_parameters')
            self.debug = config.get('print').get('debug')
            self.weights_path = config.get('evaluate').get('weights_path')
            self.test_database_pickle = config.get('evaluate').get('database')
            self.test_query_pickle = config.get('evaluate').get('query')
            self.distance_threshold = config.get('evaluate').get('distance_threshold')




PARAMS = Config()


