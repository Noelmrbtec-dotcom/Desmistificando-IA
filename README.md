# Desmistificando-IA
Processo de aprendizagem
# 🧠 Desmistificando-IA: Processo de Aprendizagem na Prática

![Status](https://img.shields.io/badge/Status-Conclu%C3%ADdo-brightgreen)
![Linguagem](https://img.shields.io/badge/C-CCS%20C%20Compiler-blue)
![Hardware](https://img.shields.io/badge/Hardware-PIC16F876A-orange)
![Simulador](https://img.shields.io/badge/Simulador-Proteus-red)

## 📖 Sobre o Projeto

A Inteligência Artificial muitas vezes parece uma "caixa preta" complexa e inalcançável. O objetivo deste repositório é **desmistificar o processo de aprendizagem de uma Rede Neural**, trazendo a matemática e a lógica para o nível do hardware.

Este projeto simula o aprendizado de um único neurônio artificial (Perceptron) rodando em um microcontrolador **PIC16F876A** de 8 bits. O código demonstra, na prática, a **Regra Delta**, mostrando como a máquina ajusta seus próprios pesos sinápticos a cada erro, até convergir para a resposta correta.

> **A Missão:** Provar que a IA avançada nada mais é do que lógica e matemática básica aplicada, iterando sobre os próprios erros!

---

## 🎥 O Experimento

No simulador (Proteus), usamos chaves mecânicas para representar o mundo real:
*   **Entrada:** Gato = `0` | Cachorro = `1`
*   **Saída Desejada:** O que queremos que o neurônio aprenda (0 ou 1).

1. O neurônio recebe as entradas.
2. Calcula a **Somatória** (Entrada × Peso) + **Bias**.
3. Passa pela **Função de Ativação**.
4. Compara a **Saída Real** com a **Saída Desejada** e calcula o **Erro**.
5. Ajusta os pesos (`W`) e o Bias iterativamente até o erro zerar!

---

## 🛠️ Hardware e Software Utilizados

*   **Microcontrolador:** PIC16F876A
*   **Simulador:** Proteus Design Suite (ISIS)
*   **Compilador:** CCS C Compiler
*   **Comunicação:** Terminal Serial (RS232 / Virtual Terminal do Proteus)

---

## 🧮 O Coração do Aprendizado (A Matemática)

O código implementa a clássica **Regra Delta (Regra de Hebb / Perceptron)** para atualização de pesos:

```c
// Cálculo do Erro
error = output_desare - output;

// Ajuste dos pesos e Bias
if(error != 0){
    input_weight += (learning_rate * input * error);
    bias_weight += (learning_rate * bias * error);
}
