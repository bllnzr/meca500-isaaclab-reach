# Checkpoints

Put skrl checkpoints here, e.g. `checkpoints/best_agent.pt`, and play them with:

```bash
python scripts/skrl/play.py --task=Isaac-Reach-Meca500-Direct-v0 --num_envs=1 --checkpoint=checkpoints/best_agent.pt
```

`*.pt` files are git-ignored by default. To publish one, force-add it:
`git add -f checkpoints/best_agent.pt`.
