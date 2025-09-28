from Iris_classicacao import mostrar_precisao, prever_flor, mostrar_grafico


def main():
    while True:
        print("\n\n======Menu======")
        print("\n1 - Mostra precisão do Modelo")
        print("2 - Prever espécie de uma Flor do Teste")
        print("3 - Mostrar gráfico de precisão")
        print("0 - Sair")

        opcao = input("\nEscolha uma opção: ")

        if opcao == '1':
            mostrar_precisao()
        elif opcao == '2':
            prever_flor()
        elif opcao == '3':
            mostrar_grafico()
        elif opcao == '0':
            print("\nSaindo...")
            break
        else:
            print("\nOpção invalida, tente novamente")


if __name__ == "__main__":
    main()
