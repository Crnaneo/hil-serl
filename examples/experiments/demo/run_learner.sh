export XLA_PYTHON_CLIENT_PREALLOCATE=false && \
export XLA_PYTHON_CLIENT_MEM_FRACTION=.3 && \
python ../../train_rlpd.py "$@" \
    --exp_name=demo \
    --checkpoint_path=learned_gripper_run \
    --demo_path=/Users/dck/Desktop/hil-serl/examples/demo_data/demo_20_demos_2026-07-07_14-09-38.pkl \
    --learner \
