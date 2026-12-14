<?php

/**
 * Plugin GLPI « assistantia » : barre de progression en direct dans un ticket pendant que
 * l'assistant (pipeline_glpi.py) prépare sa réponse, puis affichage de la réponse sans recharger
 * la page à la main.
 *
 * Le pipeline publie un suivi « … analyse votre demande … » (sans notification) au début du
 * traitement et le supprime à la fin. Ce plugin ne fait que le détecter.
 *
 * Validation (ajax/validation.php, js/validation.js) : les techniciens décident avec deux
 * boutons si une réponse nouvelle entre dans la mémoire ; le plugin écrit seulement cette
 * décision en note privée, c'est pipeline_glpi.py qui l'applique.
 */

use Glpi\Plugin\Hooks;

define('PLUGIN_ASSISTANTIA_VERSION', '1.1.0');

function plugin_version_assistantia(): array
{
    return [
        'name'         => 'Assistant IA – suivi en direct',
        'version'      => PLUGIN_ASSISTANTIA_VERSION,
        'author'       => 'Projet TAL',
        'license'      => 'GPLv3',
        'homepage'     => '',
        'requirements' => ['glpi' => ['min' => '11.0.0']],
    ];
}

function plugin_init_assistantia(): void
{
    global $PLUGIN_HOOKS;
    $PLUGIN_HOOKS[Hooks::ADD_JAVASCRIPT]['assistantia'] = ['js/attente.js', 'js/validation.js'];
}

function plugin_assistantia_check_prerequisites(): bool
{
    return true;
}

function plugin_assistantia_check_config($verbose = false): bool
{
    return true;
}
