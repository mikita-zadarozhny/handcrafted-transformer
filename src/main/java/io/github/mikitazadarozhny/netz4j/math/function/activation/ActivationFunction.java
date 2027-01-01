package io.github.mikitazadarozhny.netz4j.math.function.activation;

import io.github.mikitazadarozhny.netz4j.math.vector.Vector;

public interface ActivationFunction {

    Vector compute(Vector vector);

    double derivative(Vector vector, int index);
}
