NVCC      = /usr/local/cuda-11.8/bin/nvcc
ARCH      = -arch=sm_75
INC       = -I/home/suzunik/anaconda3/include
LIB       = -L/home/suzunik/anaconda3/lib -Xlinker -rpath,/home/suzunik/anaconda3/lib
S3_FLAGS  = -DHAVE_S3_VFD -lcurl -lcrypto

all: bin/spectf-gpu

bin/spectf-gpu: cuda/spectf_gpu.cu cuda/s5p_s3_vfd.hpp
	@mkdir -p bin
	$(NVCC) -O3 $(ARCH) -std=c++17 $(INC) $(LIB) cuda/spectf_gpu.cu -o bin/spectf-gpu -lcublas -lhdf5 -lpthread $(S3_FLAGS)

clean:
	rm -f bin/spectf-gpu
