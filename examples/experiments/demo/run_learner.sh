export XLA_PYTHON_CLIENT_PREALLOCATE=false && \
export XLA_PYTHON_CLIENT_MEM_FRACTION=.3 && \
python ../../train_rlpd.py \
    --exp_name=demo \
    --checkpoint_path=learned_gripper_rtc_run \
    --learner "$@"
