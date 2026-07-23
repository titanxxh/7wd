<?php

final class LocalTemplatePage
{
    private array $blocks = [];
    private array $outputs = [];
    private int $nextToken = 0;

    public function __construct(private string $template)
    {
    }

    public function begin_block(string $templateName, string $name): void
    {
        $begin = "<!-- BEGIN $name -->";
        $end = "<!-- END $name -->";
        if (substr_count($this->template, $begin) !== 1 || substr_count($this->template, $end) !== 1) {
            throw new RuntimeException("Local template block must be unique: $name");
        }

        $start = strpos($this->template, $begin);
        $bodyStart = $start + strlen($begin);
        $finish = strpos($this->template, $end, $bodyStart);
        if ($finish === false) {
            throw new RuntimeException("Local template block is malformed: $name");
        }

        $token = "\x1e" . $this->nextToken++ . ":$name\x1f";
        $body = substr($this->template, $bodyStart, $finish - $bodyStart);
        $this->template = substr_replace(
            $this->template,
            $token,
            $start,
            $finish + strlen($end) - $start,
        );
        $this->blocks[$name] = ['body' => $body, 'token' => $token];
        $this->outputs[$name] = '';
    }

    public function reset_subblocks(string $name): void
    {
        $this->block($name);
        $this->outputs[$name] = '';
    }

    public function insert_block(string $name, array $variables = []): void
    {
        $block = $this->block($name);
        $html = self::replaceVariables($block['body'], $variables);
        foreach ($this->blocks as $childName => $child) {
            $html = str_replace($child['token'], $this->outputs[$childName], $html);
        }
        $this->outputs[$name] .= $html;
    }

    public function render(array $variables = []): string
    {
        $html = $this->template;
        foreach ($this->blocks as $name => $block) {
            $html = str_replace($block['token'], $this->outputs[$name], $html);
        }
        return self::replaceVariables($html, $variables);
    }

    private function block(string $name): array
    {
        if (!isset($this->blocks[$name])) {
            throw new RuntimeException("Unknown local template block: $name");
        }
        return $this->blocks[$name];
    }

    private static function replaceVariables(string $html, array $variables): string
    {
        $replacements = [];
        foreach ($variables as $name => $value) {
            $replacements['{' . $name . '}'] = (string) $value;
        }
        return strtr($html, $replacements);
    }
}

class game_view
{
    public array $tpl = [
        'OVERALL_GAME_HEADER' => '',
        'OVERALL_GAME_FOOTER' => '',
    ];

    public function __construct(public object $game, public LocalTemplatePage $page)
    {
    }

    public static function _(string $text): string
    {
        return function_exists('_') ? _($text) : $text;
    }

    public function getCurrentPlayerId(): ?int
    {
        return $this->game->getCurrentPlayerId(true);
    }
}

final class LocalView
{
    public static function render(object $game): string
    {
        if (!defined('APP_BASE_PATH')) {
            define('APP_BASE_PATH', __DIR__ . '/');
        }
        require_once dirname(__DIR__, 2) . '/sevenwondersduel.view.php';

        $template = file_get_contents(dirname(__DIR__, 2) . '/sevenwondersduel_sevenwondersduel.tpl');
        if ($template === false) {
            throw new RuntimeException('Unable to read the production template');
        }

        $page = new LocalTemplatePage($template);
        $view = new view_sevenwondersduel_sevenwondersduel($game, $page);
        $view->build_page([]);
        return $page->render($view->tpl);
    }
}
