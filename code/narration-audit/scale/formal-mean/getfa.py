import kernels,inspect
def get():
 return kernels.get_kernel('kernels-community/flash-attn3',revision='23626cbe3c56da24d2436104bf702d9479d21456')
if __name__=='__main__':
 a=get();print(a,inspect.signature(a.flash_attn_func))
