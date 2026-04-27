# Triton Exercises

This is where I try to explore Triton and try to write my own kernels,
torch classes for NN etc.

`kernel` module includes core implementations of kernels.

`wrapper` module includes wrappers for the kernels.

Within those two, `linear` file includes linear layer related ops. 
`ewise` is supposed to only include elementwise operations but
for now it also includes operations like softmax, which are technically 
NOT elementwise. These will be tidied up later.

`nn` module is where I turn kernels into torch layers by defining their
backprops and etc. `backend` file under here includes the autograd
backends of whatever I implemented and `layers` file includes, layers.

Feel free to PR, open issues etc. I also generated test codes, which
are found in all other files than the ones explained.
