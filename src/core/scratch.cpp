#include "fnx_refmath.h"
#include "fnx_dump.h"
int main() { auto v = fnx::ref::from_env(); return (int)v.use_ref; }