# Веб-интерфейс DialogScribe

Клиент на SvelteKit собирается в статическое приложение. Из каталога `frontend`
с установленным Node.js 24 выполните:

```sh
npm ci
npm run check
node --test 'src/lib/**/*.test.ts'
npm run build
```

FastAPI раздаёт `build/` вместе с API. Шаг `postbuild` создаёт
`build/csp-hashes.json` для встроенных скриптов SvelteKit. При копировании
сборки сохраняйте этот файл.

`npm run dev` запускает только интерфейс. Для проверки входа, загрузки и Live
нужен также сервер: клиент обращается к API и WebSocket на том же домене.
Для локального запуска обоих компонентов см. [инструкцию проекта](../README.md).
