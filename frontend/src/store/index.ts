import { createSlice, configureStore, PayloadAction } from '@reduxjs/toolkit';
import type { UserProfile } from '../types';

const TOKEN_KEY = 'finguard_access_token';
const REFRESH_KEY = 'finguard_refresh_token';
const USER_KEY = 'finguard_user';
const THEME_KEY = 'finguard_theme';

const hasStorage = typeof window !== 'undefined' && typeof window.localStorage !== 'undefined';

function getItem(key: string): string | null {
  return hasStorage ? window.localStorage.getItem(key) : null;
}

function setItem(key: string, val: string): void {
  if (hasStorage) window.localStorage.setItem(key, val);
}

function removeItem(key: string): void {
  if (hasStorage) window.localStorage.removeItem(key);
}

function loadUser(): UserProfile | null {
  try {
    const raw = getItem(USER_KEY);
    return raw ? (JSON.parse(raw) as UserProfile) : null;
  } catch {
    return null;
  }
}

interface AuthState {
  user: UserProfile | null;
  accessToken: string | null;
  refreshToken: string | null;
}

const initialAuth: AuthState = {
  user: loadUser(),
  accessToken: getItem(TOKEN_KEY),
  refreshToken: getItem(REFRESH_KEY),
};

const authSlice = createSlice({
  name: 'auth',
  initialState: initialAuth,
  reducers: {
    setSession(state, action: PayloadAction<{ user: UserProfile; accessToken: string; refreshToken: string }>) {
      state.user = action.payload.user;
      state.accessToken = action.payload.accessToken;
      state.refreshToken = action.payload.refreshToken;
      setItem(TOKEN_KEY, action.payload.accessToken);
      setItem(REFRESH_KEY, action.payload.refreshToken);
      setItem(USER_KEY, JSON.stringify(action.payload.user));
    },
    updateUser(state, action: PayloadAction<UserProfile>) {
      state.user = action.payload;
      setItem(USER_KEY, JSON.stringify(action.payload));
    },
    clearSession(state) {
      state.user = null;
      state.accessToken = null;
      state.refreshToken = null;
      removeItem(TOKEN_KEY);
      removeItem(REFRESH_KEY);
      removeItem(USER_KEY);
    },
  },
});

interface UiState {
  theme: 'dark' | 'light';
  sidebarCollapsed: boolean;
  wsConnected: boolean;
}

const initialTheme = (getItem(THEME_KEY) as 'dark' | 'light') || 'dark';
if (typeof document !== 'undefined') {
  document.documentElement.classList.toggle('dark', initialTheme === 'dark');
}

const uiSlice = createSlice({
  name: 'ui',
  initialState: {
    theme: initialTheme,
    sidebarCollapsed: false,
    wsConnected: false,
  } as UiState,
  reducers: {
    toggleTheme(state) {
      state.theme = state.theme === 'dark' ? 'light' : 'dark';
      setItem(THEME_KEY, state.theme);
      if (typeof document !== 'undefined') document.documentElement.classList.toggle('dark', state.theme === 'dark');
    },
    setTheme(state, action: PayloadAction<'dark' | 'light'>) {
      state.theme = action.payload;
      setItem(THEME_KEY, action.payload);
      if (typeof document !== 'undefined') document.documentElement.classList.toggle('dark', action.payload === 'dark');
    },
    toggleSidebar(state) {
      state.sidebarCollapsed = !state.sidebarCollapsed;
    },
    setWsConnected(state, action: PayloadAction<boolean>) {
      state.wsConnected = action.payload;
    },
  },
});

export const { setSession, updateUser, clearSession } = authSlice.actions;
export const { toggleTheme, setTheme, toggleSidebar, setWsConnected } = uiSlice.actions;

export const store = configureStore({
  reducer: {
    auth: authSlice.reducer,
    ui: uiSlice.reducer,
  },
});

export type RootState = ReturnType<typeof store.getState>;
export type AppDispatch = typeof store.dispatch;
