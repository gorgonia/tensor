//go:build arm64 && !noasm

package tensor

const softMaxLastDimNEONAvailable = true

//go:noescape
func softmaxRowF32(n int, out, x *float32)

func softMaxLastDimRowF32(out, x []float32) bool {
	if len(x) < 4 {
		return false
	}
	softmaxRowF32(len(x), &out[0], &x[0])
	return true
}
