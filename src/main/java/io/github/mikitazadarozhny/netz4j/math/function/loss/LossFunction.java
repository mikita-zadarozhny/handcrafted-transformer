package io.github.mikitazadarozhny.netz4j.math.function.loss;

import io.github.mikitazadarozhny.netz4j.math.function.activation.ActivationFunction;
import io.github.mikitazadarozhny.netz4j.math.vector.Vector;

public interface LossFunction {

    Vector gradient(Vector expected, Vector z, Vector a);

    boolean supports(ActivationFunction outputActivation);

    double compute(Vector expected, Vector actual);

    double derivative(double expected, double actual);
}
