//go:build !arm64 || noasm

package tensor

const softMaxLastDimNEONAvailable = false

func softMaxLastDimRowF32(out, x []float32) bool {
	return false
}
