epoch = 10
checkpoint_every_epoch = 5


for cp in range(1, epoch):
    if cp % checkpoint_every_epoch == 0:
        print("saving for ", cp)
