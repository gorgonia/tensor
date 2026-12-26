package gemm

import "gonum.org/v1/gonum/blas"

// Sdot returns the sum of the products of the elements of x and y.
func (g Implementation) Sdot(n int, x []float32, incX int, y []float32, incY int) float32 {
	if incX != 1 || incY != 1 || n < 0 || len(x) < n || len(y) < n {
		return g.Implementation.Sdot(n, x, incX, y, incY)
	}
	return dot(x[:n], y[:n])
}

// Ddot returns the sum of the products of the elements of x and y.
func (g Implementation) Ddot(n int, x []float64, incX int, y []float64, incY int) float64 {
	if incX != 1 || incY != 1 || n < 0 || len(x) < n || len(y) < n {
		return g.Implementation.Ddot(n, x, incX, y, incY)
	}
	return dot(x[:n], y[:n])
}

// Sgemv calculates y = alpha * a * x + beta * y.
func (g Implementation) Sgemv(tA blas.Transpose, m, n int, alpha float32, a []float32, lda int, x []float32, incX int, beta float32, y []float32, incY int) {
	if !tryDots(tA, m, n, alpha, a, lda, x, incX, beta, y, incY) {
		g.Implementation.Sgemv(tA, m, n, alpha, a, lda, x, incX, beta, y, incY)
	}
}

// Dgemv calculates y = alpha * a * x + beta * y.
func (g Implementation) Dgemv(tA blas.Transpose, m, n int, alpha float64, a []float64, lda int, x []float64, incX int, beta float64, y []float64, incY int) {
	if !tryDots(tA, m, n, alpha, a, lda, x, incX, beta, y, incY) {
		g.Implementation.Dgemv(tA, m, n, alpha, a, lda, x, incX, beta, y, incY)
	}
}

// tryDots calculates y = a * x, unless Gonum has to do it. That is the case for transposed matrices, for vectors with gaps in
// x, for other values of alpha and beta, and for invalid arguments, for which Gonum panics.
func tryDots[T float32 | float64](tA blas.Transpose, m, n int, alpha T, a []T, lda int, x []T, incX int, beta T, y []T, incY int) bool {
	if tA != blas.NoTrans || alpha != 1 || beta != 0 || incX != 1 || incY < 1 || m < 1 || n < 1 {
		return false
	}
	if !fits(tA, m, n, len(a), lda) || len(x) < n || len(y) < (m-1)*incY+1 {
		return false
	}
	x = x[:n]
	for i := 0; i < m; i++ {
		y[i*incY] = dot(a[i*lda:i*lda+n], x)
	}
	return true
}

// dot returns the sum of the products of the elements of two slices with the same length. An addition has to wait for the one
// before it in the same sum, so eight sums are much faster than one.
func dot[T float32 | float64](x, y []T) T {
	var s0, s1, s2, s3, s4, s5, s6, s7 T
	for len(x) >= 8 && len(y) >= 8 {
		s0 += x[0] * y[0]
		s1 += x[1] * y[1]
		s2 += x[2] * y[2]
		s3 += x[3] * y[3]
		s4 += x[4] * y[4]
		s5 += x[5] * y[5]
		s6 += x[6] * y[6]
		s7 += x[7] * y[7]
		x, y = x[8:], y[8:]
	}
	y = y[:len(x)]
	for i, v := range x {
		s0 += v * y[i]
	}
	return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))
}
