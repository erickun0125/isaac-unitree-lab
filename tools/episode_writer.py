import os
import cv2
import json
import datetime
import numpy as np
import time
from .rerun_visualizer import RerunLogger
from queue import Queue, Empty
from threading import Thread
import logging_mp
logger_mp = logging_mp.get_logger(__name__)

class EpisodeWriter():
    def __init__(self, task_dir, frequency=30, image_size=[640, 480], rerun_log = True, enable_video=False):
        """
        image_size: [width, height]
        enable_video: whether to record MP4 videos
        """
        logger_mp.info("==> EpisodeWriter initializing...\n")
        self.task_dir = task_dir
        self.frequency = frequency
        self.image_size = image_size
        self.enable_video = enable_video

        self.rerun_log = rerun_log
        if self.rerun_log:
            logger_mp.info("==> RerunLogger initializing...\n")
            self.rerun_logger = RerunLogger(prefix="online/", IdxRangeBoundary = 60, memory_limit = "300MB")
            logger_mp.info("==> RerunLogger initializing ok.\n")
        
        self.data = {}
        self.episode_data = []
        self.item_id = -1
        self.episode_id = -1
        if os.path.exists(self.task_dir):
            episode_dirs = [episode_dir for episode_dir in os.listdir(self.task_dir) if 'episode_' in episode_dir]
            episode_last = sorted(episode_dirs)[-1] if len(episode_dirs) > 0 else None
            self.episode_id = 0 if episode_last is None else int(episode_last.split('_')[-1])
            logger_mp.info(f"==> task_dir directory already exist, now self.episode_id is:{self.episode_id}\n")
        else:
            os.makedirs(self.task_dir)
            logger_mp.info(f"==> episode directory does not exist, now create one.\n")
        self.data_info()
        self.text_desc()

        self.is_available = True  # Indicates whether the class is available for new operations
        # Initialize the queue and worker thread
        self.item_data_queue = Queue(-1)
        self.stop_worker = False
        self.need_save = False  # Flag to indicate when save_episode is triggered
        self.worker_thread = Thread(target=self.process_queue)
        self.worker_thread.start()

        # Video recording
        self.video_writer = None
        self.video_frames = []

        logger_mp.info("==> EpisodeWriter initialized successfully.\n")

    def data_info(self, version='1.0.0', date=None, author=None):
        self.info = {
                "version": "1.0.0" if version is None else version, 
                "date": datetime.date.today().strftime('%Y-%m-%d') if date is None else date,
                "author": "unitree" if author is None else author,
                "image": {"width":self.image_size[0], "height":self.image_size[1], "fps":self.frequency},
                "depth": {"width":self.image_size[0], "height":self.image_size[1], "fps":self.frequency},
                "audio": {"sample_rate": 16000, "channels": 1, "format":"PCM", "bits":16},    # PCM_S16
                "joint_names":{
                    "left_arm":   ['left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint', 'left_elbow_joint', 'left_wrist_roll_joint', 'left_wrist_pitch_joint', 'left_wrist_yaw_joint'],
                    "left_ee":    ['left_hand_index_0_joint', 'left_hand_index_1_joint', 'left_hand_index_2_joint', 'left_hand_middle_0_joint', 'left_hand_middle_1_joint', 'left_hand_middle_2_joint', 'left_hand_ring_0_joint', 'left_hand_ring_1_joint', 'left_hand_ring_2_joint', 'left_hand_little_0_joint', 'left_hand_little_1_joint', 'left_hand_little_2_joint', 'left_hand_thumb_0_joint', 'left_hand_thumb_1_joint', 'left_hand_thumb_2_joint'],
                    "right_arm":  ['right_shoulder_pitch_joint', 'right_shoulder_roll_joint', 'right_shoulder_yaw_joint', 'right_elbow_joint', 'right_wrist_roll_joint', 'right_wrist_pitch_joint', 'right_wrist_yaw_joint'],
                    "right_ee":   ['right_hand_index_0_joint', 'right_hand_index_1_joint', 'right_hand_index_2_joint', 'right_hand_middle_0_joint', 'right_hand_middle_1_joint', 'right_hand_middle_2_joint', 'right_hand_ring_0_joint', 'right_hand_ring_1_joint', 'right_hand_ring_2_joint', 'right_hand_little_0_joint', 'right_hand_little_1_joint', 'right_hand_little_2_joint', 'right_hand_thumb_0_joint', 'right_hand_thumb_1_joint', 'right_hand_thumb_2_joint'],
                    "body":       ['waist_pitch_joint', 'waist_yaw_joint', 'waist_roll_joint'],
                },

                "tactile_names": {
                    "left_ee": [],
                    "right_ee": [],
                }, 
                "sim_state": ""
            }
    def text_desc(self):
        self.text = {
            "goal": "Touch the red block on the table with the robot's right hand.",
            "desc": "The robot should move its right arm to touch the red block on the table. The task involves precise control of the end effector to make contact with the target object.",
            "steps": "step1: locate the red block position. step2: move the right arm towards the block. step3: touch the block with the end effector.",
        }

 
    def create_episode(self,sim_state=None):
        """
        Create a new episode.
        Returns:
            bool: True if the episode is successfully created, False otherwise.
        Note:
            Once successfully created, this function will only be available again after save_episode complete its save task.
        """
        if not self.is_available:
            logger_mp.info("==> The class is currently unavailable for new operations. Please wait until ongoing tasks are completed.")
            return False  # Return False if the class is unavailable

        # Reset episode-related data and create necessary directories
        self.item_id = -1
        self.episode_data = []
        self.episode_id = self.episode_id + 1
        
        self.episode_dir = os.path.join(self.task_dir, f"episode_{str(self.episode_id).zfill(4)}")
        self.color_dir = os.path.join(self.episode_dir, 'colors')
        self.depth_dir = os.path.join(self.episode_dir, 'depths')
        self.audio_dir = os.path.join(self.episode_dir, 'audios')
        self.json_path = os.path.join(self.episode_dir, 'data.json')
        os.makedirs(self.episode_dir, exist_ok=True)
        os.makedirs(self.color_dir, exist_ok=True)
        os.makedirs(self.depth_dir, exist_ok=True)
        os.makedirs(self.audio_dir, exist_ok=True)
        
        # Initialize video recording if enabled
        if self.enable_video:
            self.video_frames = []
            self.video_path = os.path.join(self.episode_dir, f"episode_{str(self.episode_id).zfill(4)}.mp4")
            logger_mp.info(f"==> Video recording enabled: {self.video_path}")
        
        if self.rerun_log:
            self.online_logger = RerunLogger(prefix="online/", IdxRangeBoundary = 60, memory_limit="300MB")

        self.is_available = False  # After the episode is created, the class is marked as unavailable until the episode is successfully saved
        logger_mp.info(f"==> New episode created: {self.episode_dir}")
        self.info['sim_state'] = sim_state
        return True  # Return True if the episode is successfully created
        
    def add_item(self, colors, depths=None, states=None, actions=None, tactiles=None, audios=None,sim_state=None):
        # Increment the item ID
        self.item_id += 1
        
        # Create the item data dictionary
        # Note: numpy arrays will be converted to file paths in _process_item_data
        item_data = {
            'idx': self.item_id,
            'colors': colors,
            'depths': depths,
            'states': states,
            'actions': actions,
            'tactiles': tactiles,
            'audios': audios,
            'sim_state': sim_state,
        }
        # Enqueue the item data
        self.item_data_queue.put(item_data)

    def process_queue(self):
        while not self.stop_worker or not self.item_data_queue.empty():
            # Process items in the queue
            try:
                item_data = self.item_data_queue.get(timeout=1)
                try:
                    self._process_item_data(item_data)
                except Exception as e:
                    logger_mp.info(f"Error processing item_data (idx={item_data['idx']}): {e}")
                self.item_data_queue.task_done()
            except Empty:
                pass
        
            # Check if save_episode was triggered
            if self.need_save and self.item_data_queue.empty():
                self._save_episode()

    def _process_item_data(self, item_data):
        idx = item_data['idx']
        colors = item_data.get('colors', {})
        depths = item_data.get('depths', {})
        audios = item_data.get('audios', {})

        # Save images and convert to file paths
        if colors:
            for idx_color, (color_key, color) in enumerate(colors.items()):
                if isinstance(color, np.ndarray):
                    color_name = f'{str(idx).zfill(6)}_{color_key}.jpg'
                    color_path = os.path.join(self.color_dir, color_name)
                    if not cv2.imwrite(color_path, color):
                        logger_mp.info(f"Failed to save color image {color_name}")
                    # Convert numpy array to file path for JSON serialization
                    item_data['colors'][color_key] = os.path.join('colors', color_name)
                    
                    # Collect video frames if video recording is enabled
                    if self.enable_video and color_key == 'head':  # Only record head camera
                        self.video_frames.append(color.copy())

        # Save depths and convert to file paths
        if depths:
            for idx_depth, (depth_key, depth) in enumerate(depths.items()):
                if isinstance(depth, np.ndarray):
                    depth_name = f'{str(idx).zfill(6)}_{depth_key}.jpg'
                    depth_path = os.path.join(self.depth_dir, depth_name)
                    if not cv2.imwrite(depth_path, depth):
                        logger_mp.info(f"Failed to save depth image {depth_name}")
                    # Convert numpy array to file path for JSON serialization
                    item_data['depths'][depth_key] = os.path.join('depths', depth_name)

        # Save audios
        if audios:
            for mic, audio in audios.items():
                audio_name = f'audio_{str(idx).zfill(6)}_{mic}.npy'
                np.save(os.path.join(self.audio_dir, audio_name), audio.astype(np.int16))
                item_data['audios'][mic] = os.path.join('audios', audio_name)

        # Update episode data
        self.episode_data.append(item_data)

        # Log data if necessary
        if self.rerun_log:
            curent_record_time = time.time()
            logger_mp.info(f"==> episode_id:{self.episode_id}  item_id:{idx}  current_time:{curent_record_time}")
            self.rerun_logger.log_item_data(item_data)

    def save_episode(self):
        """
        Trigger the save operation. This sets the save flag, and the process_queue thread will handle it.
        """
        self.need_save = True  # Set the save flag
        logger_mp.info(f"==> Episode saved start...")

    def _save_episode(self):
        """
        Save the episode data to a JSON file.
        """
        self.data['info'] = self.info
        self.data['text'] = self.text
        self.data['data'] = self.episode_data
        with open(self.json_path, 'w', encoding='utf-8') as jsonf:
            jsonf.write(json.dumps(self.data, indent=4, ensure_ascii=False))
        
        # Save video if enabled and frames are available
        if self.enable_video and self.video_frames:
            try:
                self._save_video()
                logger_mp.info(f"==> Video saved successfully to {self.video_path}")
            except Exception as e:
                logger_mp.info(f"==> Failed to save video: {e}")
        
        self.need_save = False     # Reset the save flag
        self.is_available = True   # Mark the class as available after saving
        logger_mp.info(f"==> Episode saved successfully to {self.json_path}.")

    def _save_video(self):
        """
        Save collected frames as MP4 video.
        """
        if not self.video_frames:
            return
        
        # Get frame dimensions
        height, width, channels = self.video_frames[0].shape
        num_frames = len(self.video_frames)
        
        # Initialize video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(self.video_path, fourcc, self.frequency, (width, height))
        
        if not video_writer.isOpened():
            raise RuntimeError(f"Failed to open video writer for {self.video_path}")
        
        # Write frames
        for frame in self.video_frames:
            video_writer.write(frame)
        
        # Release video writer
        video_writer.release()
        
        # Clear frames to save memory
        self.video_frames.clear()
        
        logger_mp.info(f"==> Video saved: {num_frames} frames, {width}x{height}, {self.frequency} fps")

    def close(self):
        """
        Stop the worker thread and ensure all tasks are completed.
        停止后台线程并确保所有任务完成
        """
        print("==>  Starting EpisodeWriter shutdown...")
        
        # 如果还有未保存的数据，先保存
        # If there is still unsaved data, save it first
        if not self.is_available:  # If self.is_available is False, it means there is still data not saved.
            print("==>  Saving unfinished episode...")
            self.save_episode()
            # 等待保存完成
            # Wait for save to complete
            while not self.is_available:
                time.sleep(0.01)
        
        # 停止工作线程
        # Stop worker thread
        print("==> Stopping worker thread...")
        self.stop_worker = True
        
        # 等待队列处理完成
        # Wait for queue processing to complete
        try:
            self.item_data_queue.join()
        except Exception as e:
            print(f"==>  Error waiting for queue completion: {e}")
        
        # 等待工作线程结束
        # Wait for worker thread to finish
        if self.worker_thread and self.worker_thread.is_alive():
            print("==>  Waiting for worker thread to finish...")
            self.worker_thread.join(timeout=5.0)  # 5秒超时
            if self.worker_thread.is_alive():
                print("==>  Warning: Worker thread did not finish within timeout")
        
        print("==> EpisodeWriter shutdown completed")