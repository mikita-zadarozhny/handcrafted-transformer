package org.mikita.transformer.math.matrix;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import tools.jackson.core.type.TypeReference;
import tools.jackson.databind.ObjectMapper;

import java.io.InputStream;
import java.math.BigDecimal;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;

class MatrixTranspositionTest {

    record MatrixTranspositionTestCase(String name, BigDecimal[][] initial, BigDecimal[][] expected) {
        @Override
        public String toString() {
            return name;
        }
    }

    @ParameterizedTest(name = "{index}: {0}")
    @MethodSource("provideMatrixTranspositionTestCases")
    void shouldTranspose(MatrixTranspositionTestCase testCase) {

        // given
        Matrix initialMatrix = Matrix.of2dArray(testCase.initial());
        Matrix expectedMatrix = Matrix.of2dArray(testCase.expected());

        // when
        Matrix actualMatrix = initialMatrix.transpose();

        // then
        assertEquals(expectedMatrix, actualMatrix);
    }

    static Stream<MatrixTranspositionTestCase> provideMatrixTranspositionTestCases()
            throws Exception {

        ObjectMapper mapper = new ObjectMapper();
        try (InputStream is = MatrixTranspositionTest.class
                .getResourceAsStream("/tests/math/matrix/matrix-transposition.json")) {
            List<MatrixTranspositionTestCase> cases = mapper.readValue(is, new TypeReference<>() {});
            return cases.stream();
        }
    }
}
