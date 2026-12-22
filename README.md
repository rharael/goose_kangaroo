# Kangaroo em Goose — coletor de pontos distintos (CPU)

Coletor de pontos distintos (DPs) para o problema do logaritmo
discreto em curva eliptica (secp256k1), escrito na linguagem
Goose e otimizado para CPU.

O programa **nao** verifica colisoes nem reconstrui a chave
privada: ele so coleta os pontos distintos em tres arquivos
binarios (`tamed.bin`, `wild_pos.bin`, `wild_neg.bin`). A
segunda fase (colisao e reconstrucao) e outro programa.

## Como rodar

```sh
goose build kangaroo.goose
./kangaroo -mode both -range 71 -half 1 \
  -target 03919f815659bc07abe79314cf65ad9dec8c2cdd90b3488633256e7d067f1501de \
  -tamed 154 -wild 153 -dp 8 -time 60 -save 10 -threads 4
```

O walk precisa do binario compilado (`goose run` nao suporta
threads). O teste de referencia roda no binario compilado:

```sh
./kangaroo -test -range 140 -mp 144 -half 1 \
  -target 031f6a332d3c5c4f2de2378c012f429cd109ba07d69690c6c701b6bb87860d6640
# test: 14/14 PASS
```

## Checkpoint e resume

A cada `-save` segundos o programa grava `kangaroo.state`
com os parametros da run, o ponto original e o ponto
tratado, a tabela de saltos, todos os cangurus, o estado
do sorteio e os contadores. Para continuar de onde parou:

```sh
./kangaroo -resume kangaroo.state -time 60 -save 10
```

O `-time` no resume e tempo adicional. O `-threads` tem
que ser o mesmo da run original.

## Otimizacoes

- Multiplicacao mod p com reducao rapida (`p = 2^256 -
  2^32 - 977`), inversao DRS62, inversao em lote de
  Montgomery com 256 cangurus por thread, saltos estilo
  JLP (256 saltos uniformes em `[0, 2^jumpBit)`, media
  calibrada), multi-thread (256 cangurus por thread).
