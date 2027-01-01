package io.github.mikitazadarozhny.netz4j.math.function.loss.impl;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import tools.jackson.core.type.TypeReference;
import tools.jackson.databind.ObjectMapper;

import java.io.InputStream;
import java.util.List;
import java.util.stream.Stream;

class BinaryCrossEntropyDerivativeTest {

    private static final double TOLERANCE = 0.0001;

    record BinaryCrossEntropyDerivativeTestCase(String name, double derivativeExpected,
                                                double derivativeActual, double expected) {
        @Override
        public String toString() {
            return name;
        }
    }

    @ParameterizedTest(name = "{index}: {0}")
    @MethodSource("provideBinaryCrossEntropyDerivativeTestCase")
    void shouldDifferentiateBinaryCrossEntropy(BinaryCrossEntropyDerivativeTestCase testCase) {
        BinaryCrossEntropy binaryCrossEntropy = new BinaryCrossEntropy();

        double actual = binaryCrossEntropy.derivative(testCase.derivativeExpected(), testCase.derivativeActual());

        Assertions.assertEquals(testCase.expected(), actual, TOLERANCE);
    }

    static Stream<BinaryCrossEntropyDerivativeTestCase> provideBinaryCrossEntropyDerivativeTestCase()
            throws Exception {

        ObjectMapper mapper = new ObjectMapper();
        try (InputStream is = BinaryCrossEntropyDerivativeTestCase.class
                .getResourceAsStream("/tests/math/function/loss/bce-derivative.json")) {
            List<BinaryCrossEntropyDerivativeTestCase> cases = mapper.readValue(is, new TypeReference<>() {
            });
            return cases.stream();
        }
    }
}
