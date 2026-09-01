import glob
import os
import pickle as pkl
import jax
from jax import numpy as jnp
import flax.linen as nn
from flax.training import checkpoints
import numpy as np
import optax
from tqdm import tqdm
from absl import app, flags

from serl_launcher.data.data_store import ReplayBuffer
from serl_launcher.utils.train_utils import concat_batches
from serl_launcher.vision.data_augmentations import batched_random_crop
from serl_launcher.networks.reward_classifier import create_classifier

from experiments.mappings import CONFIG_MAPPING


def _squeeze_chunk_dim(observations, image_keys):
    """去掉 ChunkingWrapper 引入的 frame-stack 维度 (B,1,H,W,C)->(B,H,W,C)。
    reward classifier 的 SpatialLearnedEmbeddings 要求图像为 4 维。"""
    new_obs = observations
    for k in image_keys:
        img = observations[k]
        if img.ndim == 5 and img.shape[1] == 1:
            new_obs = new_obs.copy(add_or_replace={k: img[:, 0]})
    return new_obs


FLAGS = flags.FLAGS
flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_integer("num_epochs", 150, "Number of training epochs.")
flags.DEFINE_integer("batch_size", 256, "Batch size.")
flags.DEFINE_float("lr", 1e-4, "Learning rate.")



def main(_):
    assert FLAGS.exp_name in CONFIG_MAPPING, 'Experiment folder not found.'
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    env = config.get_environment(fake_env=True, save_video=False, classifier=False)

    devices = jax.local_devices()
    
    # Create buffer for positive transitions
    pos_buffer = ReplayBuffer(
        env.observation_space,
        env.action_space,
        capacity=20000,
        include_label=True,
    )

    success_paths = glob.glob(os.path.join(os.getcwd(), "classifier_data", "*success*.pkl"))
    for path in success_paths:
        success_data = pkl.load(open(path, "rb"))
        for trans in success_data:
            if "images" in trans['observations'].keys():
                continue
            trans["labels"] = 1
            trans['actions'] = env.action_space.sample()
            pos_buffer.insert(trans)
            
    pos_iterator = pos_buffer.get_iterator(
        sample_args={
            "batch_size": FLAGS.batch_size // 2,
        },
        device=devices[0],
    )
    
    # Create buffer for negative transitions
    neg_buffer = ReplayBuffer(
        env.observation_space,
        env.action_space,
        capacity=50000,
        include_label=True,
    )
    failure_paths = glob.glob(os.path.join(os.getcwd(), "classifier_data", "*failure*.pkl"))
    for path in failure_paths:
        failure_data = pkl.load(
            open(path, "rb")
        )
        for trans in failure_data:
            if "images" in trans['observations'].keys():
                continue
            trans["labels"] = 0
            trans['actions'] = env.action_space.sample()
            neg_buffer.insert(trans)
            
    neg_iterator = neg_buffer.get_iterator(
        sample_args={
            "batch_size": FLAGS.batch_size // 2,
        },
        device=devices[0],
    )

    print(f"failed buffer size: {len(neg_buffer)}")
    print(f"success buffer size: {len(pos_buffer)}")

    rng = jax.random.PRNGKey(0)
    rng, key = jax.random.split(rng)
    pos_sample = next(pos_iterator)
    neg_sample = next(neg_iterator)
    sample = concat_batches(pos_sample, neg_sample, axis=0)

    rng, key = jax.random.split(rng)
    sample_obs = _squeeze_chunk_dim(sample["observations"], config.classifier_keys)
    classifier = create_classifier(key, 
                                   sample_obs, 
                                   config.classifier_keys,
                                   learning_rate=FLAGS.lr,
                                   )

    # 加载已有 checkpoint（如果存在）
    ckpt_dir = os.path.join(os.getcwd(), "classifier_ckpt/")
    if os.path.exists(ckpt_dir):
        classifier = checkpoints.restore_checkpoint(ckpt_dir, classifier)
        print(f"Resumed from checkpoint step {int(classifier.step)}")
    else:
        print("No checkpoint found, training from scratch.")

    def data_augmentation_fn(rng, observations):
        for pixel_key in config.classifier_keys:
            observations = observations.copy(
                add_or_replace={
                    pixel_key: batched_random_crop(
                        observations[pixel_key], rng, padding=4, num_batch_dims=1
                    )
                }
            )
        return observations

    @jax.jit
    def train_step(state, batch, key):
        def loss_fn(params):
            logits = state.apply_fn(
                {"params": params}, batch["observations"], rngs={"dropout": key}, train=True
            )
            return optax.sigmoid_binary_cross_entropy(logits, batch["labels"]).mean()

        grad_fn = jax.value_and_grad(loss_fn)
        loss, grads = grad_fn(state.params)
        logits = state.apply_fn(
            {"params": state.params}, batch["observations"], train=False, rngs={"dropout": key}
        )
        preds = nn.sigmoid(logits)
        labels = batch["labels"]
        train_accuracy = jnp.mean((preds >= 0.5) == labels)
        # 分别统计正/负样本的平均预测概率，判断模型是否在分离两类
        pos_prob = jnp.sum(preds * labels) / (jnp.sum(labels) + 1e-8)
        neg_prob = jnp.sum(preds * (1.0 - labels)) / (jnp.sum(1.0 - labels) + 1e-8)

        return state.apply_gradients(grads=grads), loss, train_accuracy, pos_prob, neg_prob

    for epoch in tqdm(range(FLAGS.num_epochs)):
        # Sample equal number of positive and negative examples
        pos_sample = next(pos_iterator)
        neg_sample = next(neg_iterator)
        # Merge and create labels
        batch = concat_batches(
            pos_sample, neg_sample, axis=0
        )
        rng, key = jax.random.split(rng)
        obs = _squeeze_chunk_dim(batch["observations"], config.classifier_keys)
        obs = data_augmentation_fn(key, obs)
        batch = batch.copy(
            add_or_replace={
                "observations": obs,
                "labels": batch["labels"][..., None],
            }
        )
            
        rng, key = jax.random.split(rng)
        classifier, train_loss, train_accuracy, pos_prob, neg_prob = train_step(classifier, batch, key)

        print(
            f"Epoch: {epoch+1}, Train Loss: {train_loss:.4f}, Train Accuracy: {train_accuracy:.4f}, "
            f"pos_prob: {pos_prob:.3f}, neg_prob: {neg_prob:.3f}"
        )

    checkpoints.save_checkpoint(
        ckpt_dir,
        classifier,
        step=int(classifier.step),
        overwrite=True,
    )
    

if __name__ == "__main__":
    app.run(main)
