libliving_order.so: spatial_order.c
	$(CC) -O3 -std=c11 -fPIC -shared -o $@.tmp $< -lm
	mv $@.tmp $@
