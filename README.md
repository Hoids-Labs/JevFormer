# JevFormer

## Routine clean up

1. git clean up:

    ```bash
    git gc          # routine cleanup of unreachable objects + repack
    git repack -ad  # aggressive repack
    ```

2. clean old runs from [checkpoints/](src/vae/checkpoints/)
