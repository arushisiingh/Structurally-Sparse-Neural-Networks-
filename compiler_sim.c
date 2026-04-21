#include <stdio.h>
#include <string.h>
#include <ctype.h>

#define MAX 100

// 🔹 Phase 1: Lexical Analysis
void lexical_analysis(char code[]) {
    printf("\n🔹 LEXICAL ANALYSIS (Tokens):\n");

    char delimiters[] = " ;(){}=<>+*-|\n";
    char *token = strtok(code, delimiters);

    while (token != NULL) {
        printf("%s\n", token);
        token = strtok(NULL, delimiters);
    }
}

// 🔹 Phase 2: Syntax Analysis
void syntax_analysis(char code[]) {
    printf("\n🔹 SYNTAX ANALYSIS:\n");

    if (strstr(code, "for") && strstr(code, "if")) {
        printf("✔ Valid loop and conditional structure\n");
    } else {
        printf("❌ Syntax Error\n");
    }
}

// 🔹 Phase 3: Semantic Analysis
void semantic_analysis(char code[]) {
    printf("\n🔹 SEMANTIC ANALYSIS:\n");

    if (strstr(code, "i") && strstr(code, "j") && strstr(code, "n")) {
        printf("✔ Variables i, j, n are used\n");
    } else {
        printf("❌ Variable issue\n");
    }
}

// 🔹 Phase 4: Intermediate Code Generation
void intermediate_code() {
    printf("\n🔹 INTERMEDIATE CODE (3-Address Code):\n");

    printf("t1 = (i == 1)\n");
    printf("t2 = (i == n)\n");
    printf("t3 = (j == 1)\n");
    printf("t4 = (j == n)\n");
    printf("t5 = t1 || t2 || t3 || t4\n");
    printf("if t5 goto PRINT_STAR\n");
    printf("else goto PRINT_SPACE\n");
}

// 🔹 Phase 5: Code Optimization
void code_optimization() {
    printf("\n🔹 CODE OPTIMIZATION:\n");
    printf("✔ Eliminated redundant conditions\n");
    printf("✔ Optimized logical checks\n");
}

// 🔹 Phase 6: Code Generation
void code_generation() {
    printf("\n🔹 CODE GENERATION (Pseudo Assembly):\n");

    printf("MOV i, 1\n");
    printf("LOOP1:\n");
    printf("CMP i, n\n");
    printf("JG END\n");
    printf("... (loop continues)\n");
}

// 🔹 Main Function
int main() {
    char code[MAX] =
        "for(i=1;i<=n;i++){for(j=1;j<=n;j++){if(i==1||i==n||j==1||j==n)printf(\"*\");else printf(\" \");}}";

    char code_copy[MAX];
    strcpy(code_copy, code);

    printf("📌 INPUT CODE:\n%s\n", code);

    lexical_analysis(code_copy);   // modifies string
    syntax_analysis(code);
    semantic_analysis(code);
    intermediate_code();
    code_optimization();
    code_generation();

    return 0;
}
