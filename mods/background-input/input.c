#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdbool.h>
#include <stdint.h>

#define INPUT_MESSAGE (WM_APP + 0x41)
#define INPUT_READY 0x44504254L
#define START_LEVEL_KEY 0x100

static const wchar_t window_class[] = L"Dashbot.GeometryDash.Input.1";

typedef void *(*SharedDirector)(void);
typedef void *(*KeyboardDispatcher)(void *director);
typedef bool (*DispatchKey)(void *dispatcher, int key, bool held, bool repeat, double timestamp);
typedef void *(*LevelManager)(void);
typedef void *(*GetMainLevel)(void *manager, int id, bool omit_level_string);
typedef void *(*PlayScene)(void *level, bool omit_objects);
typedef bool (*ReplaceScene)(void *director, void *scene);

static SharedDirector shared_director;
static KeyboardDispatcher keyboard_dispatcher;
static DispatchKey dispatch_key;
static ReplaceScene replace_scene;
static uintptr_t game_base;
static double counter_frequency;

static bool supported_build(HMODULE game) {
    const IMAGE_DOS_HEADER *dos = (const IMAGE_DOS_HEADER *)game;
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) {
        return false;
    }
    const IMAGE_NT_HEADERS64 *pe = (const IMAGE_NT_HEADERS64 *)((const char *)game + dos->e_lfanew);
    return pe->Signature == IMAGE_NT_SIGNATURE
        && pe->OptionalHeader.Magic == IMAGE_NT_OPTIONAL_HDR64_MAGIC
        && pe->FileHeader.TimeDateStamp == 0x6ad2d987
        && pe->OptionalHeader.SizeOfImage == 0x00c9d000;
}

static bool start_main_level(int level_id) {
    // Windows addresses from the Geode bindings for Geometry Dash 2.2091.
    LevelManager level_manager = (LevelManager)(game_base + 0x219280);
    GetMainLevel get_main_level = (GetMainLevel)(game_base + 0x21bba0);
    PlayScene play_scene = (PlayScene)(game_base + 0x503930);
    void *director = shared_director();
    void *manager = level_manager();
    if (!director || !manager) {
        return false;
    }
    void *level = get_main_level(manager, level_id, false);
    void *scene = level ? play_scene(level, false) : NULL;
    return scene && replace_scene(director, scene);
}

static LRESULT CALLBACK handle_message(HWND window, UINT message, WPARAM key, LPARAM value) {
    if (message != INPUT_MESSAGE) {
        return DefWindowProcW(window, message, key, value);
    }
    if (key == 0 && value == 0) {
        return INPUT_READY;
    }
    if (key == 0 && value == -3) {
        return start_main_level(1) ? 3 : -3;
    }
    if (key == START_LEVEL_KEY && value >= 1 && value <= 22) {
        return start_main_level((int)value) ? 3 : -3;
    }
    if ((key != VK_SPACE && key != 'R') || (value != 0 && value != 1)) {
        return -1;
    }

    void *director = shared_director();
    void *dispatcher = director ? keyboard_dispatcher(director) : NULL;
    LARGE_INTEGER counter;
    if (!dispatcher || !QueryPerformanceCounter(&counter)) {
        return -2;
    }
    double timestamp = (double)counter.QuadPart / counter_frequency;
    return dispatch_key(dispatcher, (int)key, value == 1, false, timestamp) ? 2 : 1;
}

__declspec(dllexport) void geodeCustomEntry(void) {
    HMODULE game = GetModuleHandleW(NULL);
    HMODULE cocos = GetModuleHandleW(L"libcocos2d.dll");
    HMODULE mod = GetModuleHandleW(L"dashbot.background-input.dll");
    LARGE_INTEGER frequency;
    if (!game || !cocos || !mod || !supported_build(game) || !QueryPerformanceFrequency(&frequency)) {
        return;
    }
    game_base = (uintptr_t)game;
    counter_frequency = (double)frequency.QuadPart;
    shared_director = (SharedDirector)GetProcAddress(cocos,
        "?sharedDirector@CCDirector@cocos2d@@SAPEAV12@XZ");
    keyboard_dispatcher = (KeyboardDispatcher)GetProcAddress(cocos,
        "?getKeyboardDispatcher@CCDirector@cocos2d@@UEAAPEAVCCKeyboardDispatcher@2@XZ");
    dispatch_key = (DispatchKey)GetProcAddress(cocos,
        "?dispatchKeyboardMSG@CCKeyboardDispatcher@cocos2d@@QEAA_NW4enumKeyCodes@2@_N1N@Z");
    replace_scene = (ReplaceScene)GetProcAddress(cocos,
        "?replaceScene@CCDirector@cocos2d@@QEAA_NPEAVCCScene@2@@Z");
    if (!shared_director || !keyboard_dispatcher || !dispatch_key || !replace_scene) {
        return;
    }

    WNDCLASSW descriptor = {
        .lpfnWndProc = handle_message,
        .hInstance = mod,
        .lpszClassName = window_class,
    };
    if (RegisterClassW(&descriptor)) {
        CreateWindowExW(0, window_class, L"", 0, 0, 0, 0, 0, HWND_MESSAGE, NULL, mod, NULL);
    }
}
