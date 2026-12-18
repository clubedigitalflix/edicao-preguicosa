# Edição Preguiçosa

Você grava, o app edita. Tudo no celular, sem servidor e sem custo.

## O que ele faz
- **Corte inteligente:** tira as pausas e deixa só a sua voz, ignorando batidas, móveis e outros barulhos.
- **Corte manual:** toque num ponto da linha do tempo para cortar ou manter um trecho.
- **Zoom automático:** alterna perto e longe nas pausas da fala (Nenhum, Suave, Médio ou Grande).
- **Títulos de impacto:** um por trecho, com estilo (Faixa, Elegante, Impacto, Neon), cores prontas, tamanho e tempo na tela.
- **Legenda com IA:** a IA ouve o vídeo no próprio aparelho e escreve a legenda; você corrige numa caixa de texto, como um texto normal.
- **Logomarca:** sua logo num canto do vídeo.
- **Exporta no celular:** gera o vídeo pronto (MP4 quando o navegador permite).

Nada é enviado para a internet: o vídeo é processado no próprio aparelho.

## Como usar
O app é um único arquivo: `index.html`. Abra no navegador do celular (Chrome recomendado).

A legenda usa arquivos da pasta `ia/`, que precisam ser servidos junto com o `index.html` (por um endereço http/https, não abrindo o arquivo direto).

## Créditos
- Reconhecimento de fala: modelo Whisper (OpenAI, licença MIT), versões ONNX `onnx-community/whisper-base_timestamped` (legenda simples, automática) e `onnx-community/whisper-small_timestamped` (mais precisa, opcional).
- Execução no navegador: Transformers.js (Hugging Face, licença Apache-2.0) e ONNX Runtime Web (Microsoft, licença MIT).
- Exportação quadro a quadro: mp4box.js (GPAC, licença BSD-3-Clause) e mp4-muxer (Vanilagy, licença MIT). As licenças estão na pasta lib.
- Músicas de fundo: faixas instrumentais próprias, criadas no Suno com direito de uso comercial. Detalhes em musicas/LICENCA.md.
