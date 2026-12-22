package org.mikita.transformer.math.vector;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import tools.jackson.core.type.TypeReference;
import tools.jackson.databind.ObjectMapper;

import java.io.InputStream;
import java.math.BigDecimal;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;

public class VectorScaleTest {

    record ValidVectorScaleTestCase(String name, BigDecimal[] initial, BigDecimal scalar, BigDecimal[] expected) {
        @Override
        public String toString() {
            return name;
        }
    }

    @ParameterizedTest(name = "{index}: {0}")
    @MethodSource("provideValidVectorScaleTestCases")
    void shouldDotProduct_whenVectorsAreCompatible(ValidVectorScaleTestCase testCase) {

        // given
        Vector initialVector = Vector.of(testCase.initial());
        Vector expectedVector = Vector.of(testCase.expected());

        // when
        Vector actualVector = initialVector.scaled(testCase.scalar);

        // then
        assertEquals(expectedVector, actualVector);
    }

    static Stream<ValidVectorScaleTestCase> provideValidVectorScaleTestCases()
            throws Exception {

        ObjectMapper mapper = new ObjectMapper();
        try (InputStream is = ValidVectorScaleTestCase.class
                .getResourceAsStream("/tests/math/vector/vector-scale.json")) {
            List<ValidVectorScaleTestCase> cases = mapper.readValue(is, new TypeReference<>() {
            });
            return cases.stream();
        }
    }
}
