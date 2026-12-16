import os
import logging
#from tensorboardX import SummaryWriter

def init_logger_and_writer(log_path, tensorboard_dir_path=''):
    logging.basicConfig(format='[%(asctime)s-%(levelname)s]: %(message)s',
                        filename=log_path,
                        filemode='a',  # append mode
                        level=logging.INFO)
    logger = logging.getLogger("DRU.trainer")
    logger.addHandler(logging.StreamHandler())

    #writer = SummaryWriter(tensorboard_dir_path, flush_secs=10)

    return logger